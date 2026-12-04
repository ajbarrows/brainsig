"""
Linear residualization transformer for removing covariate effects from features.

Reproduces the BPt ``LinearResidualizer`` used in ``brain_signature`` as a
plain scikit-learn transformer with no BPt dependency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

class LinearResidualizer(BaseEstimator, TransformerMixin):
    """
    Remove linear covariate effects from features via OLS residualization.

    Fits an OLS regression predicting every feature column from the covariate
    columns and subtracts the covariate-explained part. Covariate columns are
    dropped from the output; only feature columns remain.

    Matches BPt's ``LinearResidualizer`` (``demean=True``, ``dummy_code=True``,
    ``fit_intercept=True``) as configured in ``brain_signature``:

    - Categorical covariates (``category``, string or object dtype) are dummy
      coded with ``OneHotEncoder(drop="first", handle_unknown="ignore")``.
    - Covariates are then de-meaned with the means from ``fit``.
    - The output is ``X - prediction + intercept``. Because the covariates are
      de-meaned, each feature keeps its training mean rather than being
      centered at zero.

    Parameters
    ----------
    covariate_cols : list[str]
        Column names to treat as covariates. These columns must be present in
        every DataFrame passed to ``fit`` and ``transform``. They are removed
        from the output.

    Attributes
    ----------
    reg_ : LinearRegression
        OLS model fitted on the training data.
    feature_cols_ : list of str
        Names of the non-covariate columns, in their original order.
    categorical_covariates_ : list of str
        Covariates that were dummy coded.
    numeric_covariates_ : list of str
        Covariates used as they are.
    encoder_ : OneHotEncoder or None
        Encoder for the categorical covariates, or ``None`` if there are none.
    means_ : np.ndarray
        Means of the processed covariates on the fit data.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({
    ...     "age": rng.standard_normal(100),
    ...     "feat_a": rng.standard_normal(100),
    ...     "feat_b": rng.standard_normal(100),
    ... })
    >>> resid = LinearResidualizer(covariate_cols=["age"])
    >>> resid.fit(df)
    LinearResidualizer(covariate_cols=['age'])
    >>> out = resid.transform(df)
    >>> list(out.columns)
    ['feat_a', 'feat_b']
    """

    def __init__(self, covariate_cols: list[str]) -> None:
        self.covariate_cols = covariate_cols

    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        return isinstance(series.dtype, pd.CategoricalDtype) or not (
            pd.api.types.is_numeric_dtype(series.dtype)
        )

    def _covariate_matrix(self, X: pd.DataFrame, *, fit: bool) -> np.ndarray:
        """
        Dummy code and de-mean the covariates.

        Parameters
        ----------
        X : pd.DataFrame
            Data containing the covariate columns.
        fit : bool
            Whether to fit the encoder and the means.

        Returns
        -------
        np.ndarray
            Processed covariate matrix, shape ``(n_samples, n_covariate_terms)``.
        """
        if fit:
            self.categorical_covariates_ = [
                c for c in self.covariate_cols if self._is_categorical(X[c])
            ]
            self.numeric_covariates_ = [
                c for c in self.covariate_cols
                if c not in self.categorical_covariates_
            ]

        parts = [X[self.numeric_covariates_].to_numpy(dtype=float)]
        if self.categorical_covariates_:
            cats = X[self.categorical_covariates_].astype(object).to_numpy()
            if fit:
                self.encoder_ = OneHotEncoder(
                    drop="first", sparse_output=False, handle_unknown="ignore",
                ).fit(cats)
            parts.append(self.encoder_.transform(cats))
        elif fit:
            self.encoder_ = None

        covars = np.hstack(parts)
        if fit:
            self.means_ = covars.mean(axis=0)
        return covars - self.means_

    def fit(self, X: pd.DataFrame, y: None = None) -> LinearResidualizer:  # noqa: ARG002
        """
        Fit OLS of the features on the covariates using the training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training data containing both covariate columns and feature columns.
        y : None, default=None
            Unused; present for scikit-learn API compatibility.

        Returns
        -------
        self : LinearResidualizer
            Fitted transformer.

        Raises
        ------
        ValueError
            If any ``covariate_cols`` are absent from ``X``.
        """
        missing = [c for c in self.covariate_cols if c not in X.columns]
        if missing:
            msg = f"covariate_cols not found in X: {missing}"
            raise ValueError(msg)
        self.feature_cols_ = [c for c in X.columns if c not in self.covariate_cols]

        C = self._covariate_matrix(X, fit=True)
        F = X[self.feature_cols_].to_numpy(dtype=float)
        self.reg_ = LinearRegression(fit_intercept=True).fit(C, F)
        return self

    def transform(self, X: pd.DataFrame, y: None = None) -> pd.DataFrame:  # noqa: ARG002
        """
        Residualize features and return a DataFrame without covariate columns.

        Parameters
        ----------
        X : pd.DataFrame
            Data containing both covariate columns and feature columns.
        y : None, default=None
            Unused; present for scikit-learn API compatibility.

        Returns
        -------
        pd.DataFrame
            Residualized features, covariate columns removed. Shape is
            ``(n_samples, len(X.columns) - len(covariate_cols))``.

        Raises
        ------
        ValueError
            If any ``covariate_cols`` are absent from ``X``. If ``fit`` has not
            been called, scikit-learn's ``NotFittedError`` (a ``ValueError``
            subclass) is raised.
        """
        check_is_fitted(self, "reg_")
        missing = [c for c in self.covariate_cols if c not in X.columns]
        if missing:
            msg = f"covariate_cols not found in X: {missing}"
            raise ValueError(msg)

        C = self._covariate_matrix(X, fit=False)
        F = X[self.feature_cols_].to_numpy(dtype=float)
        residuals = F - self.reg_.predict(C) + self.reg_.intercept_
        return pd.DataFrame(residuals, index=X.index, columns=self.feature_cols_)

    def get_feature_names_out(self, input_features: None = None) -> np.ndarray:  # noqa: ARG002
        """
        Return the output feature names (the non-covariate columns).

        Parameters
        ----------
        input_features : None, default=None
            Unused; present for scikit-learn API compatibility.

        Returns
        -------
        np.ndarray
            Output feature names.
        """
        check_is_fitted(self, "reg_")
        return np.asarray(self.feature_cols_, dtype=object)
