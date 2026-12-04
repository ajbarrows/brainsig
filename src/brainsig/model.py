"""
A module to fit elastic net logistic regression.

This module implements ``ElasticNetClassifier`` (a generic multi-target
classifier for preprocessed ``Dataset`` objects) and ``NeuralSignature`` (the
paired-condition fMRI signature, which reproduces the ``brain_signature``
pipeline).

Both use the same hyperparameter search as ``brain_signature``, which uses
BPt's ``Model("elastic", params=1)`` with a default ``ParamSearch``: a random
search of 10 candidates over ``C ~ LogUniform(1e-5, 1e5)``,
``l1_ratio ~ Uniform(0.01, 1)`` and ``class_weight in {None, "balanced"}``,
``saga`` solver with ``max_iter=100``, scored by the Matthews correlation
coefficient on 3 inner folds.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import sklearn
from joblib import dump
from joblib import load as joblib_load
from scipy.stats import loguniform, uniform
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    get_scorer,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.model_selection import cross_validate as sk_cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, label_binarize

from brainsig.cv import GroupedKFold
from brainsig.residualizer import LinearResidualizer

if TYPE_CHECKING:
    from pathlib import Path

    from brainsig.dataset import Dataset
    from brainsig.neural_dataset import NeuralSignatureDataset

# BPt's "elastic classifier" search space (BPt/default/params/model_params.py)
DEFAULT_C_RANGE = (1e-5, 1e5)
DEFAULT_L1_RATIO_RANGE = (0.01, 1.0)
DEFAULT_CLASS_WEIGHTS = (None, "balanced")

# BPt's "base robust" scaler (BPt/default/params/scaler_params.py)
ROBUST_QUANTILE_RANGE = (5.0, 95.0)

_SKLEARN_PENALTY_DEPRECATED = tuple(
    int(x) for x in sklearn.__version__.split(".")[:2]
) >= (1, 8)


def make_logistic(
    max_iter: int = 100, random_state: int | None = None,
) -> LogisticRegression:
    """
    Build an elastic net logistic regression with the ``saga`` solver.

    Parameters
    ----------
    max_iter : int, default=100
        Maximum solver iterations (BPt's default is 100).
    random_state : int | None, default=None
        Seed for the solver.

    Returns
    -------
    LogisticRegression
        Unfitted estimator; ``C``, ``l1_ratio`` and ``class_weight`` are set by
        the search.
    """
    kwargs = {"solver": "saga", "l1_ratio": 0.5, "max_iter": max_iter}
    if not _SKLEARN_PENALTY_DEPRECATED:
        # Before scikit-learn 1.8 l1_ratio is ignored unless penalty is set.
        kwargs["penalty"] = "elasticnet"
    return LogisticRegression(random_state=random_state, **kwargs)


def make_param_distributions(
    prefix: str = "",
    c_range: tuple = DEFAULT_C_RANGE,
    l1_ratio_range: tuple = DEFAULT_L1_RATIO_RANGE,
    class_weights: tuple = DEFAULT_CLASS_WEIGHTS,
) -> dict:
    """
    Build the random-search distributions used by ``brain_signature``.

    Parameters
    ----------
    prefix : str, default=''
        Prefix for parameter names, e.g. ``"classifier__"`` in a pipeline.
    c_range : tuple, default=DEFAULT_C_RANGE
        Bounds of the log-uniform distribution for ``C``: ``(1e-5, 1e5)``.
    l1_ratio_range : tuple, default=DEFAULT_L1_RATIO_RANGE
        Bounds of the uniform distribution for ``l1_ratio``: ``(0.01, 1.0)``.
    class_weights : tuple, default=DEFAULT_CLASS_WEIGHTS
        Choices for ``class_weight``: ``(None, "balanced")``.

    Returns
    -------
    dict
        ``param_distributions`` for ``RandomizedSearchCV``.
    """
    lo, hi = l1_ratio_range
    return {
        f"{prefix}C": loguniform(*c_range),
        f"{prefix}l1_ratio": uniform(loc=lo, scale=hi - lo),
        f"{prefix}class_weight": list(class_weights),
    }


def _final_estimator(estimator: object) -> LogisticRegression:
    """
    Return the fitted logistic regression inside a search and/or pipeline.

    Parameters
    ----------
    estimator : object
        A fitted ``RandomizedSearchCV``, ``Pipeline`` or ``LogisticRegression``.

    Returns
    -------
    LogisticRegression
        The final fitted classifier.
    """
    if hasattr(estimator, "best_estimator_"):
        estimator = estimator.best_estimator_
    if isinstance(estimator, Pipeline):
        estimator = estimator[-1]
    return estimator


def _class_1_index(estimator: object) -> int:
    """
    Return the ``predict_proba`` column for class 1 (condition 1).

    Parameters
    ----------
    estimator : object
        A fitted classifier with a ``classes_`` attribute.

    Returns
    -------
    int
        Column index of class 1.
    """
    return list(estimator.classes_).index(1)


class ElasticNetClassifier:
    """
    Elastic Net Logistic Regression classifier for preprocessed tabular data.

    Fits one model per target column of a ``Dataset``. Hyperparameters are
    tuned by the same random search ``brain_signature`` uses (see the module
    docstring), with stratified inner folds. Performance is estimated by outer
    stratified cross-validation.

    Parameters
    ----------
    inner_folds : int, default=3
        Number of folds for the inner hyperparameter search.
    outer_folds : int, default=5
        Number of folds for outer cross-validation.
    inner_scoring : str, default='matthews_corrcoef'
        Scoring metric for the inner hyperparameter search.
    outer_scoring : dict | None, default=None
        Scoring metrics for outer CV. If None, uses accuracy, macro F1 and
        one-vs-rest ROC AUC.
    n_iter : int, default=10
        Number of hyperparameter candidates sampled by the random search.
    c_range : tuple, default=DEFAULT_C_RANGE
        Bounds of the log-uniform search distribution for ``C``: ``(1e-5, 1e5)``.
    l1_ratio_range : tuple, default=DEFAULT_L1_RATIO_RANGE
        Bounds of the uniform search distribution for ``l1_ratio``: ``(0.01, 1.0)``.
    class_weights : tuple, default=DEFAULT_CLASS_WEIGHTS
        Choices for ``class_weight``: ``(None, "balanced")``.
    max_iter : int, default=100
        Maximum number of solver iterations.
    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all processors.
    random_state : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    models : dict
        Fitted ``LogisticRegression`` (with the selected hyperparameters) for
        each target.
    cv_results : dict
        Cross-validation results for each target. ``"estimator"`` holds each
        fold's fitted ``LogisticRegression``.
    target_names : list
        Names of target variables.
    """

    def __init__(
        self,
        inner_folds: int = 3,
        outer_folds: int = 5,
        inner_scoring: str = "matthews_corrcoef",
        outer_scoring: dict | None = None,
        n_iter: int = 10,
        c_range: tuple = DEFAULT_C_RANGE,
        l1_ratio_range: tuple = DEFAULT_L1_RATIO_RANGE,
        class_weights: tuple = DEFAULT_CLASS_WEIGHTS,
        max_iter: int = 100,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.inner_scoring = inner_scoring
        self.outer_scoring = outer_scoring or {
            "acc": "accuracy",
            "f1": "f1_macro",
            "auc": "roc_auc_ovr",
        }
        self.inner_folds = inner_folds
        self.outer_folds = outer_folds
        self.n_iter = n_iter
        self.c_range = c_range
        self.l1_ratio_range = l1_ratio_range
        self.class_weights = class_weights
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.inner_cv = self.build_cv_scheme(self.inner_folds, self.random_state)
        self.outer_cv = self.build_cv_scheme(self.outer_folds, self.random_state)
        self.dataset = None

        self.models = {}
        self.cv_results = {}
        self.target_names = []

    def define_model(self) -> RandomizedSearchCV:
        """
        Create the hyperparameter search over elastic net logistic regression.

        Returns
        -------
        RandomizedSearchCV
            Unfitted search; refits the best candidate on all data it is given.
        """
        return RandomizedSearchCV(
            make_logistic(self.max_iter, self.random_state),
            make_param_distributions(
                "", self.c_range, self.l1_ratio_range, self.class_weights,
            ),
            n_iter=self.n_iter,
            scoring=self.inner_scoring,
            cv=self.inner_cv,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def build_cv_scheme(
        self,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> StratifiedKFold:
        """
        Build a stratified k-fold cross-validation scheme.

        Parameters
        ----------
        n_splits : int, default=5
            Number of folds for cross-validation.
        random_state : int, default=42
            Random seed for reproducible splits.

        Returns
        -------
        StratifiedKFold
            Configured cross-validation splitter.
        """
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )

    def _target(self, y: np.ndarray, i: int) -> np.ndarray:
        return y[:, i] if len(self.target_names) > 1 else y.ravel()

    def fit_model(self, dataset: Dataset, *, keep_dataset: bool = True) -> None:
        """
        Fit elastic net models for each target variable.

        Parameters
        ----------
        dataset : Dataset
            Dataset object containing X_train and y_train arrays.
        keep_dataset : bool, default=True
            Whether to store the dataset as an instance attribute.
        """
        self.target_names = list(dataset.target_labels.keys())

        if keep_dataset:
            self.dataset = dataset

        for i, target_name in enumerate(self.target_names):
            search = self.define_model()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                search.fit(dataset.X_train, self._target(dataset.y_train, i))
            self.models[target_name] = search.best_estimator_

    def predict(self, dataset: Dataset) -> dict:
        """
        Make predictions on test set for all targets.

        Parameters
        ----------
        dataset : Dataset
            Dataset object containing X_test arrays.

        Returns
        -------
        dict
            Dictionary with predictions for each target, containing y_pred,
            y_pred_proba, and y_true arrays.
        """
        self.predictions = {}

        for i, (target_name, model) in enumerate(self.models.items()):
            self.predictions[target_name] = {
                "y_pred": model.predict(dataset.X_test),
                "y_pred_proba": model.predict_proba(dataset.X_test),
                "y_true": self._target(dataset.y_test, i),
            }

        return self.predictions

    def cross_validate(self, dataset: Dataset) -> dict:
        """
        Perform nested cross-validation for each target variable.

        Parameters
        ----------
        dataset : Dataset
            Dataset object containing training data.

        Returns
        -------
        dict
            Cross-validation results for each target, including scores, row
            indices and each fold's fitted estimator.
        """
        self.target_names = list(dataset.target_labels.keys())

        for i, target_name in enumerate(self.target_names):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                cv_result = sk_cross_validate(
                    self.define_model(),
                    dataset.X_train,
                    self._target(dataset.y_train, i),
                    cv=self.outer_cv,
                    scoring=self.outer_scoring,
                    return_indices=True,
                    return_estimator=True,
                    return_train_score=True,
                )
            cv_result["best_params"] = [
                est.best_params_ for est in cv_result["estimator"]
            ]
            cv_result["estimator"] = [
                est.best_estimator_ for est in cv_result["estimator"]
            ]
            self.cv_results[target_name] = cv_result

        return self.cv_results

    def get_cv_coefs(
        self, dataset: Dataset, *, exponentiate: bool = False,
    ) -> pd.DataFrame:
        """
        Extract coefficients from cross-validated models.

        Parameters
        ----------
        dataset : Dataset
            Dataset object with feature names and target labels.
        exponentiate : bool, default=False
            If True, exponentiate coefficients to get odds ratios.

        Returns
        -------
        pd.DataFrame
            DataFrame with coefficients indexed by cv_fold, target_variable,
            and target class.
        """
        all_coefs = pd.DataFrame()

        clean_feature_names = [
            name.removeprefix("num__").removeprefix("cat__")
            for name in dataset.feature_names
        ]

        for i, (target_name, cv_result) in enumerate(self.cv_results.items()):
            target_labels = dataset.target_labels[target_name]
            if target_labels is None:
                target_labels = sorted(
                    np.unique(self._target(dataset.y_train, i)),
                )

            for fold, model in enumerate(cv_result["estimator"]):
                coef_matrix = _final_estimator(model).coef_

                if coef_matrix.shape[0] == 1:
                    rows = [(coef_matrix[0], target_labels[-1])]
                else:
                    rows = zip(coef_matrix, target_labels, strict=False)

                for coef_row, class_label in rows:
                    coef_df = (
                        pd.DataFrame([coef_row], columns=clean_feature_names)
                        .assign(
                            cv_fold=fold,
                            target_variable=target_name,
                            target=class_label,
                        )
                        .set_index(["cv_fold", "target_variable", "target"])
                    )
                    all_coefs = pd.concat([all_coefs, coef_df])

        if exponentiate:
            numeric_cols = all_coefs.select_dtypes(include=[np.number]).columns
            all_coefs[numeric_cols] = np.exp(all_coefs[numeric_cols])

        return all_coefs

    def get_model_scores(self, dataset: Dataset | None = None) -> pd.DataFrame:  # noqa: ARG002
        """
        Get fit statistics for the model trained on the full dataset.

        Parameters
        ----------
        dataset : Dataset | None, default=None
            Unused. Kept for API consistency.

        Returns
        -------
        pd.DataFrame
            DataFrame with accuracy, F1, and AUC scores for the fitted model,
            with columns: value, partition, metric, target, target_label.
        """
        all_scores = pd.DataFrame()

        if hasattr(self, "predictions") and self.predictions:
            for target_name, pred_data in self.predictions.items():
                y_true, y_pred = pred_data["y_true"], pred_data["y_pred"]
                y_pred_proba = pred_data["y_pred_proba"]

                unique_classes = np.unique(y_true)
                is_binary = len(unique_classes) == 2
                f1_per_class = f1_score(y_true, y_pred, average=None)

                if is_binary:
                    auc_val = roc_auc_score(y_true, y_pred_proba[:, 1])
                    auc_per_class = [auc_val, auc_val]
                else:
                    auc_per_class = roc_auc_score(
                        y_true,
                        y_pred_proba,
                        multi_class="ovr",
                        average=None,
                    )

                acc_score = accuracy_score(y_true, y_pred)

                for i, class_label in enumerate(unique_classes):
                    class_scores = {
                        "acc": acc_score,
                        "f1": f1_per_class[i],
                        "auc": auc_per_class[i],
                    }
                    for metric, score in class_scores.items():
                        fitted_scores = pd.DataFrame(
                            {
                                "value": [score],
                                "partition": ["test_holdout"],
                                "metric": [metric],
                                "target": [target_name],
                                "target_label": [class_label],
                            },
                        )
                        all_scores = pd.concat([all_scores, fitted_scores])

        return all_scores

    def get_cv_model_scores(self, dataset: Dataset | None = None) -> pd.DataFrame:
        """
        Get fit statistics for each validation fold separately.

        Parameters
        ----------
        dataset : Dataset | None, default=None
            Dataset object with target labels for multi-class score interpretation.

        Returns
        -------
        pd.DataFrame
            DataFrame with accuracy, F1, and AUC scores per CV fold,
            with columns: cv_fold, value, partition, metric, target, target_label.
        """
        all_scores = pd.DataFrame()

        for target_name, cv_result in self.cv_results.items():
            target_labels = None
            if dataset and hasattr(dataset, "target_labels"):
                target_labels = dataset.target_labels.get(target_name)

            for k, v in cv_result.items():
                splits = k.split("_")
                if splits[0] not in ["train", "test"]:
                    continue
                if target_labels and len(target_labels) > 2 and v.ndim > 1:
                    labelled = [
                        (v[:, i], label) for i, label in enumerate(target_labels)
                    ]
                else:
                    labelled = [(v, None)]
                for values, label in labelled:
                    cv_scores = (
                        pd.DataFrame({"value": values})
                        .assign(
                            partition=splits[0],
                            metric=splits[1],
                            target=target_name,
                            target_label=label,
                        )
                        .reset_index(names=["cv_fold"])
                    )
                    all_scores = pd.concat([all_scores, cv_scores])

        return all_scores

    def get_roc_curve(self, dataset: Dataset | None = None) -> pd.DataFrame:  # noqa: ARG002
        """
        Get ROC curve data for the model trained on the full dataset.

        Parameters
        ----------
        dataset : Dataset | None, default=None
            Unused. Kept for API consistency.

        Returns
        -------
        pd.DataFrame
            Long-format DataFrame with one row per threshold point, with columns:
            fpr, tpr, threshold, target, target_label.
        """
        all_curves = pd.DataFrame()

        if not (hasattr(self, "predictions") and self.predictions):
            return all_curves

        for target_name, pred_data in self.predictions.items():
            all_curves = pd.concat(
                [
                    all_curves,
                    _roc_frames(pred_data["y_true"], pred_data["y_pred_proba"])
                    .assign(target=target_name),
                ],
            )

        return all_curves.reset_index(drop=True)

    def get_cv_roc_curves(self, dataset: Dataset) -> pd.DataFrame:
        """
        Get ROC curve data for each validation fold.

        Parameters
        ----------
        dataset : Dataset
            Dataset object providing X_train and y_train for fold reconstruction.

        Returns
        -------
        pd.DataFrame
            Long-format DataFrame with one row per threshold point, with columns:
            cv_fold, partition, fpr, tpr, threshold, target, target_label.
        """
        all_curves = pd.DataFrame()

        for i, target_name in enumerate(self.target_names):
            cv_result = self.cv_results.get(target_name)
            if cv_result is None:
                continue
            y_target = self._target(dataset.y_train, i)

            for fold_idx, estimator in enumerate(cv_result["estimator"]):
                for partition in ("train", "test"):
                    idx = cv_result["indices"][partition][fold_idx]
                    curve_df = _roc_frames(
                        y_target[idx], estimator.predict_proba(dataset.X_train[idx]),
                    ).assign(
                        cv_fold=fold_idx, partition=partition, target=target_name,
                    )
                    all_curves = pd.concat([all_curves, curve_df])

        return all_curves.reset_index(drop=True)


def _roc_frames(y_true: np.ndarray, y_proba: np.ndarray) -> pd.DataFrame:
    """
    Build ROC curve rows for binary or one-vs-rest multiclass predictions.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_proba : np.ndarray
        Predicted probabilities, one column per class in sorted label order.

    Returns
    -------
    pd.DataFrame
        Columns fpr, tpr, threshold, target_label.
    """
    classes = np.unique(y_true)
    frames = []
    if len(classes) == 2:
        fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
        frames.append(
            pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})
            .assign(target_label=classes[1]),
        )
    else:
        y_bin = label_binarize(y_true, classes=classes)
        for j, label in enumerate(classes):
            fpr, tpr, thresholds = roc_curve(y_bin[:, j], y_proba[:, j])
            frames.append(
                pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})
                .assign(target_label=label),
            )
    return pd.concat(frames)


class NeuralSignature:
    """
    Neural signature classifier for fMRI task condition discrimination.

    Reproduces the ``brain_signature`` pipeline in scikit-learn. One pipeline
    is fit per training set (each outer fold, and the final refit):

    1. ``RobustScaler(quantile_range=(5, 95))`` on numeric features and
       one-hot encoding of categorical features.
    2. ``LinearResidualizer`` removing the dataset's covariates (skipped when
       the dataset has none).
    3. Elastic net logistic regression, tuned by a random search over
       grouped inner folds (see the module docstring).

    Every split (outer folds and inner folds) keeps each group (family or
    subject) together, so both of a subject's condition rows are always on
    the same side.

    The signature score of a subject is::

        P(condition=1 | condition-1 data) - P(condition=1 | condition-0 data)

    and the signature map is the Haufe transform of the model refit on the
    whole training split, computed on the raw training features.

    Parameters
    ----------
    inner_folds : int, default=3
        Number of grouped folds for the inner hyperparameter search.
    outer_folds : int, default=5
        Number of grouped folds for outer cross-validation.
    inner_scoring : str, default='matthews_corrcoef'
        Scoring metric for the inner hyperparameter search.
    outer_scoring : dict | None, default=None
        Scoring metrics for outer CV and the test split, as
        ``{name: scorer}``. If None, uses BPt's binary defaults: Matthews
        correlation (``"mcc"``), ROC AUC (``"auc"``) and balanced accuracy
        (``"bacc"``).
    n_iter : int, default=10
        Number of hyperparameter candidates sampled by the random search.
    c_range : tuple, default=DEFAULT_C_RANGE
        Bounds of the log-uniform search distribution for ``C``: ``(1e-5, 1e5)``.
    l1_ratio_range : tuple, default=DEFAULT_L1_RATIO_RANGE
        Bounds of the uniform search distribution for ``l1_ratio``: ``(0.01, 1.0)``.
    class_weights : tuple, default=DEFAULT_CLASS_WEIGHTS
        Choices for ``class_weight``: ``(None, "balanced")``.
    max_iter : int, default=100
        Maximum number of solver iterations.
    n_jobs : int, default=-1
        Number of parallel jobs for the search. -1 uses all processors.
    random_state : int, default=42
        Random seed for folds, the search and the solver.

    Attributes
    ----------
    model_ : Pipeline or None
        Pipeline refit on the whole training split with the selected
        hyperparameters (set by ``fit``).
    best_params_ : dict or None
        Hyperparameters selected for ``model_``.
    predictions_ : dict or None
        Test-split predictions of ``model_``: ``y_true``, ``y_pred`` and
        ``y_pred_proba`` (probability of condition 1).
    cv_results_ : dict or None
        Outer cross-validation results: ``estimator`` (each fold's fitted
        pipeline), ``best_params``, ``indices`` (``train``/``test`` row
        positions in ``X_train``), and ``train_<metric>``/``test_<metric>``
        score arrays.
    signature_scores : pd.DataFrame or None
        Most recent output of ``compute_signature_scores``.

    Examples
    --------
    >>> ds = NeuralSignatureDataset(
    ...     cond1_df, cond0_df, subject_id_col="subject_id",
    ...     covariate_cols=["age", "sex", "site"], group_col="family_id",
    ... )
    >>> sig = NeuralSignature(random_state=42)
    >>> sig.cross_validate(ds)
    >>> sig.fit(ds)
    >>> weights = sig.compute_haufe_features(ds)
    >>> scores = sig.get_signature_scores(ds)
    """

    def __init__(
        self,
        inner_folds: int = 3,
        outer_folds: int = 5,
        inner_scoring: str = "matthews_corrcoef",
        outer_scoring: dict | None = None,
        n_iter: int = 10,
        c_range: tuple = DEFAULT_C_RANGE,
        l1_ratio_range: tuple = DEFAULT_L1_RATIO_RANGE,
        class_weights: tuple = DEFAULT_CLASS_WEIGHTS,
        max_iter: int = 100,
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.inner_folds = inner_folds
        self.outer_folds = outer_folds
        self.inner_scoring = inner_scoring
        self.outer_scoring = outer_scoring or {
            "mcc": "matthews_corrcoef",
            "auc": "roc_auc",
            "bacc": "balanced_accuracy",
        }
        self.n_iter = n_iter
        self.c_range = c_range
        self.l1_ratio_range = l1_ratio_range
        self.class_weights = class_weights
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.model_ = None
        self.best_params_ = None
        self.predictions_ = None
        self.cv_results_ = None
        self.signature_scores = None

    # ------------------------------------------------------------------ #
    # Pipeline construction and fitting
    # ------------------------------------------------------------------ #

    def build_pipeline(self, dataset: NeuralSignatureDataset) -> Pipeline:
        """
        Build the unfitted preprocessing and classifier pipeline.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset whose feature and covariate columns the pipeline uses.

        Returns
        -------
        Pipeline
            Steps ``preprocess``, ``residualize`` and ``classifier``.
        """
        X = dataset.X_train[dataset.feature_cols]
        numeric = list(X.select_dtypes(include=[np.number]).columns)
        categorical = [c for c in dataset.feature_cols if c not in numeric]

        transformers = [
            ("num", RobustScaler(quantile_range=ROBUST_QUANTILE_RANGE), numeric),
        ]
        if categorical:
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(
                        drop="if_binary",
                        sparse_output=False,
                        handle_unknown="ignore",
                    ),
                    categorical,
                ),
            )
        if dataset.covariate_cols:
            transformers.append(("cov", "passthrough", dataset.covariate_cols))

        preprocess = ColumnTransformer(
            transformers, verbose_feature_names_out=False,
        ).set_output(transform="pandas")

        residualize = (
            LinearResidualizer(covariate_cols=list(dataset.covariate_cols))
            if dataset.covariate_cols
            else "passthrough"
        )

        return Pipeline(
            [
                ("preprocess", preprocess),
                ("residualize", residualize),
                ("classifier", make_logistic(self.max_iter, self.random_state)),
            ],
        )

    def _search(self, dataset: NeuralSignatureDataset) -> RandomizedSearchCV:
        return RandomizedSearchCV(
            self.build_pipeline(dataset),
            make_param_distributions(
                "classifier__",
                self.c_range,
                self.l1_ratio_range,
                self.class_weights,
            ),
            n_iter=self.n_iter,
            scoring=self.inner_scoring,
            cv=GroupedKFold(self.inner_folds, random_state=self.random_state),
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def _fit_search(
        self,
        dataset: NeuralSignatureDataset,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
    ) -> RandomizedSearchCV:
        search = self._search(dataset)
        with warnings.catch_warnings():
            # BPt fits with mute_warnings=True; saga at max_iter=100 often
            # stops before full convergence.
            warnings.simplefilter("ignore", ConvergenceWarning)
            search.fit(X, y, groups=groups)
        return search

    @staticmethod
    def _model_columns(dataset: NeuralSignatureDataset) -> list:
        return list(dataset.feature_cols) + list(dataset.covariate_cols)

    def fit(self, dataset: NeuralSignatureDataset) -> None:
        """
        Fit the signature model on the whole training split.

        Tunes hyperparameters by grouped inner CV, refits the best pipeline on
        all training subjects, and predicts the test split (if any).

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset with a group-level train/test split.
        """
        cols = self._model_columns(dataset)
        search = self._fit_search(
            dataset, dataset.X_train[cols], dataset.y_train, dataset.groups_train,
        )
        self.model_ = search.best_estimator_
        self.best_params_ = search.best_params_

        self.predictions_ = None
        if len(dataset.y_test) > 0:
            X_test = dataset.X_test[cols]
            self.predictions_ = {
                "y_true": dataset.y_test,
                "y_pred": self.model_.predict(X_test),
                "y_pred_proba": self.model_.predict_proba(X_test)[
                    :, _class_1_index(self.model_),
                ],
            }

    def cross_validate(self, dataset: NeuralSignatureDataset) -> dict:
        """
        Run grouped nested cross-validation on the training split.

        Each outer fold holds out whole groups (and so both condition rows of
        each held-out subject) and tunes hyperparameters by grouped inner CV
        on the remaining rows.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset with a group-level train/test split.

        Returns
        -------
        dict
            Cross-validation results (also stored as ``cv_results_``).
        """
        cols = self._model_columns(dataset)
        X = dataset.X_train[cols]
        y = dataset.y_train
        groups = dataset.groups_train
        outer_cv = GroupedKFold(self.outer_folds, random_state=self.random_state)
        scorers = {name: get_scorer(s) for name, s in self.outer_scoring.items()}

        results = {
            "estimator": [],
            "best_params": [],
            "indices": {"train": [], "test": []},
        }
        for partition in ("train", "test"):
            for name in scorers:
                results[f"{partition}_{name}"] = []

        for train_idx, test_idx in outer_cv.split(X, y, groups):
            search = self._fit_search(
                dataset, X.iloc[train_idx], y[train_idx], groups[train_idx],
            )
            est = search.best_estimator_
            results["estimator"].append(est)
            results["best_params"].append(search.best_params_)
            results["indices"]["train"].append(train_idx)
            results["indices"]["test"].append(test_idx)
            for partition, idx in (("train", train_idx), ("test", test_idx)):
                for name, scorer in scorers.items():
                    results[f"{partition}_{name}"].append(
                        scorer(est, X.iloc[idx], y[idx]),
                    )

        for key, value in results.items():
            if key.startswith(("train_", "test_")):
                results[key] = np.asarray(value)

        self.cv_results_ = results
        return results

    # ------------------------------------------------------------------ #
    # Signature scores
    # ------------------------------------------------------------------ #

    def _require_fit(self) -> None:
        if self.model_ is None:
            msg = (
                "Model must be fitted before computing signature scores. "
                "Call fit() first."
            )
            raise ValueError(msg)

    def _require_cv(self, caller: str) -> None:
        if self.cv_results_ is None:
            msg = f"Must run cross_validate() before calling {caller}()."
            raise ValueError(msg)

    def compute_signature_scores(
        self,
        condition1_data: pd.DataFrame,
        condition0_data: pd.DataFrame,
        *,
        subject_ids: list | None = None,
    ) -> pd.DataFrame:
        """
        Score subjects with the model refit on the training split.

        The neural signature score is::

            score = P(y=1 | condition1_data) - P(y=1 | condition0_data)

        Parameters
        ----------
        condition1_data : pd.DataFrame
            Raw condition-1 data, one row per subject, with the dataset's
            feature and covariate columns (e.g. ``dataset.condition1``).
        condition0_data : pd.DataFrame
            Raw condition-0 data with the same rows and columns.
        subject_ids : list | None, default=None
            Subject identifiers. If None, uses sequential indices.

        Returns
        -------
        pd.DataFrame
            Columns subject_id, condition1_prob, condition0_prob,
            signature_score.

        Raises
        ------
        ValueError
            If the model hasn't been fitted yet or if data shapes don't match.
        """
        self._require_fit()

        if condition1_data.shape != condition0_data.shape:
            msg = (
                f"Data shapes must match. Got condition1: {condition1_data.shape}, "
                f"condition0: {condition0_data.shape}"
            )
            raise ValueError(msg)

        n_subjects = condition1_data.shape[0]
        if subject_ids is None:
            subject_ids = list(range(n_subjects))
        elif len(subject_ids) != n_subjects:
            msg = (
                f"Number of subject_ids ({len(subject_ids)}) must match "
                f"number of subjects ({n_subjects})"
            )
            raise ValueError(msg)

        col = _class_1_index(self.model_)
        condition1_probs = self.model_.predict_proba(condition1_data)[:, col]
        condition0_probs = self.model_.predict_proba(condition0_data)[:, col]

        results = pd.DataFrame(
            {
                "subject_id": subject_ids,
                "condition1_prob": condition1_probs,
                "condition0_prob": condition0_probs,
                "signature_score": condition1_probs - condition0_probs,
            },
        )
        self.signature_scores = results
        return results

    def get_signature_scores(
        self, dataset: NeuralSignatureDataset, source: str = "refit",
    ) -> pd.DataFrame:
        """
        Signature scores for every subject in the dataset.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset used for ``fit`` and/or ``cross_validate``.
        source : str, default='refit'
            ``"refit"`` scores every subject with the training-split refit
            (in-sample for training subjects), the default in
            ``brain_signature``. ``"oof"`` scores each training subject with
            the outer-CV model that held them out, and each test subject with
            the mean of all fold models' probabilities.

        Returns
        -------
        pd.DataFrame
            Columns subject_id, condition1_prob, condition0_prob,
            signature_score and split (``"train"`` or ``"test"``).

        Raises
        ------
        ValueError
            If *source* is not recognized.
        """
        cols = self._model_columns(dataset)
        cond1 = dataset.condition1[cols]
        cond0 = dataset.condition0[cols]

        if source == "refit":
            scores = self.compute_signature_scores(
                cond1, cond0, subject_ids=list(dataset.subject_ids),
            )
        elif source == "oof":
            scores = self._oof_scores(dataset, cond1, cond0)
        else:
            msg = f"source must be 'refit' or 'oof', not {source!r}"
            raise ValueError(msg)

        return scores.assign(split=dataset.split)

    def _oof_scores(
        self,
        dataset: NeuralSignatureDataset,
        cond1: pd.DataFrame,
        cond0: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Out-of-fold signature scores, paired by subject.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset used for ``cross_validate``.
        cond1 : pd.DataFrame
            Condition-1 model inputs for all subjects.
        cond0 : pd.DataFrame
            Condition-0 model inputs for all subjects.

        Returns
        -------
        pd.DataFrame
            Columns subject_id, condition1_prob, condition0_prob,
            signature_score.
        """
        self._require_cv("get_signature_scores(source='oof')")
        subjects = pd.Index(dataset.subject_ids)
        total1 = np.zeros(len(subjects))
        total0 = np.zeros(len(subjects))
        count = np.zeros(len(subjects))

        for est, test_idx in zip(
            self.cv_results_["estimator"],
            self.cv_results_["indices"]["test"],
            strict=True,
        ):
            held_out = subjects.get_indexer(
                np.unique(dataset.subjects_train[test_idx]),
            )
            col = _class_1_index(est)
            total1[held_out] += est.predict_proba(cond1.iloc[held_out])[:, col]
            total0[held_out] += est.predict_proba(cond0.iloc[held_out])[:, col]
            count[held_out] += 1

        unseen = np.flatnonzero(count == 0)
        if len(unseen) > 0:
            for est in self.cv_results_["estimator"]:
                col = _class_1_index(est)
                total1[unseen] += est.predict_proba(cond1.iloc[unseen])[:, col]
                total0[unseen] += est.predict_proba(cond0.iloc[unseen])[:, col]
            count[unseen] = len(self.cv_results_["estimator"])

        p1 = total1 / count
        p0 = total0 / count
        return pd.DataFrame(
            {
                "subject_id": dataset.subject_ids,
                "condition1_prob": p1,
                "condition0_prob": p0,
                "signature_score": p1 - p0,
            },
        )

    # ------------------------------------------------------------------ #
    # Feature weights
    # ------------------------------------------------------------------ #

    def get_best_cv_model(self, metric: str = "auc") -> tuple:
        """
        Return the outer-fold estimator with the highest validation score.

        Parameters
        ----------
        metric : str, default='auc'
            Outer-CV scoring key to rank folds by. Must match a key in
            ``outer_scoring`` (e.g. ``'auc'``, ``'mcc'``, ``'bacc'``).

        Returns
        -------
        estimator : Pipeline
            The best outer-fold pipeline.
        train_idx : np.ndarray
            Row positions in ``dataset.X_train`` of that fold's training rows.

        Raises
        ------
        ValueError
            If ``cross_validate`` has not been called yet, or if *metric* is
            not found in the CV results.
        """
        self._require_cv("get_best_cv_model")

        score_key = f"test_{metric}"
        if score_key not in self.cv_results_:
            available = [k for k in self.cv_results_ if k.startswith("test_")]
            msg = (
                f"Metric '{metric}' not found in CV results. "
                f"Available test metrics: {available}"
            )
            raise ValueError(msg)

        best_fold = int(np.argmax(self.cv_results_[score_key]))
        return (
            self.cv_results_["estimator"][best_fold],
            self.cv_results_["indices"]["train"][best_fold],
        )

    @staticmethod
    def _haufe_transform(
        X: np.ndarray,
        y_pred: np.ndarray,
        chunk_size: int = 10000,
    ) -> np.ndarray:
        """
        Compute Haufe-transformed activation patterns from model predictions.

        Implements the formula from Haufe et al. (2014): activation patterns
        are the covariance between feature data and model output, which
        produces interpretable maps even when features are correlated.

        Uses chunked computation to avoid large intermediate arrays when the
        feature dimension is high (e.g., vertex-wise neuroimaging data).

        Parameters
        ----------
        X : np.ndarray
            Feature matrix.
        y_pred : np.ndarray
            Scalar model predictions (e.g. predicted probabilities).
        chunk_size : int, default=10000
            Number of features to process per chunk.

        Returns
        -------
        np.ndarray, shape (n_features,)
            Haufe activation pattern, one value per feature.
        """
        n = len(X)
        X_mean = X.mean(axis=0)
        y_centered = y_pred - y_pred.mean()

        if chunk_size >= X.shape[1]:
            return ((X - X_mean).T @ y_centered) / n

        result = np.zeros(X.shape[1])
        for i in range(0, X.shape[1], chunk_size):
            end = min(i + chunk_size, X.shape[1])
            result[i:end] = (X[:, i:end] - X_mean[i:end]).T @ y_centered
        return result / n

    def compute_haufe_features(
        self, dataset: NeuralSignatureDataset, method: str = "refit",
    ) -> pd.Series:
        """
        Compute the Haufe-transformed signature map.

        The map is the covariance of each raw (unscaled, unresidualized)
        numeric feature with the predicted probability of condition 1, as in
        ``brain_signature``. Positive weights mean higher in condition 1 than
        condition 0. Non-numeric features are left out.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset used for ``fit`` and/or ``cross_validate``.
        method : str, default='refit'
            ``"refit"`` (the ``brain_signature`` default) uses the model from
            ``fit`` on all training rows. ``"best_fold"`` (its legacy method)
            uses the outer-CV model with the highest test ROC AUC, on that
            fold's training rows.

        Returns
        -------
        pd.Series
            Haufe activation weights indexed by feature name.

        Raises
        ------
        ValueError
            If *method* is not recognized.
        """
        cols = self._model_columns(dataset)
        X = dataset.X_train[cols]

        if method == "refit":
            self._require_fit()
            estimator = self.model_
        elif method == "best_fold":
            estimator, train_idx = self.get_best_cv_model(metric="auc")
            X = X.iloc[train_idx]
        else:
            msg = f"method must be 'refit' or 'best_fold', not {method!r}"
            raise ValueError(msg)

        y_pred = estimator.predict_proba(X)[:, _class_1_index(estimator)]
        numeric = list(
            X[dataset.feature_cols].select_dtypes(include=[np.number]).columns,
        )
        weights = self._haufe_transform(X[numeric].to_numpy(dtype=float), y_pred)
        return pd.Series(weights, index=numeric)

    def get_coefficients(
        self,
        dataset: NeuralSignatureDataset | None = None,  # noqa: ARG002
        *,
        exponentiate: bool = False,
    ) -> pd.DataFrame:
        """
        Get classifier coefficients from each outer-CV fold.

        Coefficients apply to the scaled, residualized features the classifier
        sees; use ``compute_haufe_features`` for an interpretable map.

        Parameters
        ----------
        dataset : NeuralSignatureDataset | None, default=None
            Unused. Kept for API consistency.
        exponentiate : bool, default=False
            If True, exponentiate coefficients to get odds ratios.

        Returns
        -------
        pd.DataFrame
            One row per fold (index ``cv_fold``), one column per feature.
        """
        self._require_cv("get_coefficients")
        rows = []
        for est in self.cv_results_["estimator"]:
            names = est[:-1].get_feature_names_out()
            rows.append(pd.Series(est[-1].coef_[0], index=names))
        coefs = pd.DataFrame(rows).rename_axis("cv_fold")
        return np.exp(coefs) if exponentiate else coefs

    # ------------------------------------------------------------------ #
    # Performance
    # ------------------------------------------------------------------ #

    def get_model_scores(self, dataset: NeuralSignatureDataset) -> pd.DataFrame:
        """
        Score the training-split refit on the test split.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset used for ``fit``.

        Returns
        -------
        pd.DataFrame
            Columns value, partition (``"test_holdout"``) and metric, one row
            per ``outer_scoring`` metric. Empty if there is no test split.
        """
        self._require_fit()
        if len(dataset.y_test) == 0:
            return pd.DataFrame(columns=["value", "partition", "metric"])
        X_test = dataset.X_test[self._model_columns(dataset)]
        return pd.DataFrame(
            [
                {
                    "value": get_scorer(scorer)(self.model_, X_test, dataset.y_test),
                    "partition": "test_holdout",
                    "metric": name,
                }
                for name, scorer in self.outer_scoring.items()
            ],
        )

    def get_cv_model_scores(
        self, dataset: NeuralSignatureDataset | None = None,  # noqa: ARG002
    ) -> pd.DataFrame:
        """
        Get fit statistics for each outer-CV fold.

        Parameters
        ----------
        dataset : NeuralSignatureDataset | None, default=None
            Unused. Kept for API consistency.

        Returns
        -------
        pd.DataFrame
            Columns cv_fold, value, partition and metric.
        """
        self._require_cv("get_cv_model_scores")
        frames = []
        for key, values in self.cv_results_.items():
            if not key.startswith(("train_", "test_")):
                continue
            partition, metric = key.split("_", 1)
            frames.append(
                pd.DataFrame({"value": values})
                .assign(partition=partition, metric=metric)
                .reset_index(names=["cv_fold"]),
            )
        return pd.concat(frames, ignore_index=True)

    def get_roc_curve(
        self, dataset: NeuralSignatureDataset | None = None,  # noqa: ARG002
    ) -> pd.DataFrame:
        """
        Get the test-split ROC curve of the training-split refit.

        Parameters
        ----------
        dataset : NeuralSignatureDataset | None, default=None
            Unused. Kept for API consistency.

        Returns
        -------
        pd.DataFrame
            Columns fpr, tpr, threshold. Empty if ``fit`` has not been called
            or there is no test split.
        """
        if not self.predictions_:
            return pd.DataFrame()
        fpr, tpr, thresholds = roc_curve(
            self.predictions_["y_true"], self.predictions_["y_pred_proba"],
        )
        return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})

    def get_cv_roc_curves(self, dataset: NeuralSignatureDataset) -> pd.DataFrame:
        """
        Get ROC curves for each outer-CV fold's training and test rows.

        Parameters
        ----------
        dataset : NeuralSignatureDataset
            Dataset used for ``cross_validate``.

        Returns
        -------
        pd.DataFrame
            Columns fpr, tpr, threshold, cv_fold and partition.
        """
        self._require_cv("get_cv_roc_curves")
        X = dataset.X_train[self._model_columns(dataset)]
        frames = []
        for fold, est in enumerate(self.cv_results_["estimator"]):
            col = _class_1_index(est)
            for partition in ("train", "test"):
                idx = self.cv_results_["indices"][partition][fold]
                fpr, tpr, thresholds = roc_curve(
                    dataset.y_train[idx], est.predict_proba(X.iloc[idx])[:, col],
                )
                frames.append(
                    pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})
                    .assign(cv_fold=fold, partition=partition),
                )
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str | Path) -> None:
        """
        Save the fitted model to disk using joblib.

        Parameters
        ----------
        path : str | Path
            File path to save the model to (e.g. 'model.joblib').
        """
        dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> NeuralSignature:
        """
        Load a saved model from disk.

        Parameters
        ----------
        path : str | Path
            File path of the saved model.

        Returns
        -------
        NeuralSignature
            The loaded model instance.
        """
        return joblib_load(path)

