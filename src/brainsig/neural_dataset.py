"""
A module for creating paired-condition neural signature datasets.

This module provides the NeuralSignatureDataset class, which holds cleaned
paired-condition data with a group-level train/test split. All fitted
preprocessing (scaling and covariate residualization) happens inside the
``NeuralSignature`` pipeline, so it is refit within every cross-validation
fold, as in ``brain_signature``.
"""

import logging

import numpy as np
import pandas as pd

from brainsig.cv import group_train_test_split

logger = logging.getLogger(__name__)


class NeuralSignatureDataset:
    """
    A dataset for paired-condition neural signature analysis.

    Accepts two DataFrames (one row per subject, one DataFrame per condition),
    removes missing data, and splits subjects into train and test sets by
    group, so that every member of a group (a family, or a single subject)
    stays on one side of the split with both of their condition rows.

    The data are kept raw. ``NeuralSignature`` scales features, residualizes
    them against the covariates, and fits the classifier inside one pipeline
    that is refit for every cross-validation fold.

    Parameters
    ----------
    condition1_df : pd.DataFrame
        DataFrame for condition 1 (positive class). Rows are subjects,
        columns are features, covariates and identifiers.
    condition0_df : pd.DataFrame
        DataFrame for condition 0 (negative class). Must have the same rows
        and columns as *condition1_df*.
    subject_id_col : str or None, default=None
        Column holding subject identifiers. It is removed from the features.
        Subject IDs must match row by row between the two DataFrames. If None,
        integer indices are used.
    covariate_cols : list of str or None, default=None
        Columns to residualize out of the features inside the model pipeline.
        They never enter the model as predictors. Categorical covariates
        (``category``, string or object dtype), such as site or scanner, are
        dummy coded. If None, no residualization is done.
    group_col : str or None, default=None
        Column holding a grouping variable such as a family ID. Every split
        (train/test, outer CV, inner CV) keeps each group together, so
        siblings never fall on both sides. Must match between the two
        DataFrames. Subjects with a missing group become their own group. If
        None, each subject is its own group.
    missing_threshold : float, default=0.5
        Columns with a fraction of missing values above this threshold are
        dropped.
    test_size : float, default=0.2
        Proportion of groups held out as the test split. ``0`` keeps every
        subject in training.
    random_state : int or None, default=None
        Seed for the train/test split.
    verbose : bool, default=True
        If True, log information about dropped columns and subjects.

    Attributes
    ----------
    subject_ids : np.ndarray
        All subject IDs after cleaning, matching the rows of *condition1* and
        *condition0*.
    groups : np.ndarray
        Group label of each subject, aligned with *subject_ids*.
    split : np.ndarray
        ``"train"`` or ``"test"`` for each subject, aligned with *subject_ids*.
    condition1 : pd.DataFrame
        Raw condition-1 features and covariates for all subjects.
    condition0 : pd.DataFrame
        Raw condition-0 features and covariates for all subjects.
    X_train : pd.DataFrame
        Raw training features and covariates (condition-1 rows, then
        condition-0 rows), shape ``(2*N_train, F + C)``.
    X_test : pd.DataFrame
        Raw test features and covariates, shape ``(2*N_test, F + C)``.
    y_train : np.ndarray
        Binary labels for training rows: 1s then 0s.
    y_test : np.ndarray
        Binary labels for test rows: 1s then 0s.
    subjects_train : np.ndarray
        Subject ID of each training row.
    subjects_test : np.ndarray
        Subject ID of each test row.
    groups_train : np.ndarray
        Group label of each training row.
    groups_test : np.ndarray
        Group label of each test row.
    feature_cols : list of str
        Feature (non-covariate) columns.
    covariate_cols : list of str
        Covariate columns (empty if none).
    feature_names : np.ndarray
        Same as *feature_cols*, as an array.
    target_labels : dict
        ``{"condition": [0, 1]}``.
    dropped_summary : dict
        Summary of dropped data with keys ``all_missing_cols``,
        ``high_missing_cols``, and ``subjects_dropped``.

    Raises
    ------
    ValueError
        If the DataFrames differ in row count, subject IDs or group labels
        differ between them, an identifier column is missing, or a covariate
        column is missing after missing-data handling.
    """

    def __init__(
        self,
        condition1_df: pd.DataFrame,
        condition0_df: pd.DataFrame,
        subject_id_col: str | None = None,
        covariate_cols: list[str] | None = None,
        group_col: str | None = None,
        missing_threshold: float = 0.5,
        test_size: float = 0.2,
        random_state: int | None = None,
        *,
        verbose: bool = True,
    ) -> None:
        if condition1_df.shape[0] != condition0_df.shape[0]:
            msg = (
                f"condition1_df and condition0_df must have the same number "
                f"of rows, got {condition1_df.shape[0]} and "
                f"{condition0_df.shape[0]}"
            )
            raise ValueError(msg)

        condition1_df = condition1_df.reset_index(drop=True)
        condition0_df = condition0_df.reset_index(drop=True)

        subject_ids = self._pop_paired_column(
            condition1_df, condition0_df, subject_id_col, "Subject IDs",
        )
        if subject_ids is None:
            subject_ids = np.arange(condition1_df.shape[0])
        else:
            condition1_df = condition1_df.drop(columns=[subject_id_col])
            condition0_df = condition0_df.drop(columns=[subject_id_col])

        groups = self._pop_paired_column(
            condition1_df, condition0_df, group_col, "Group labels",
        )
        if groups is None:
            groups = subject_ids.copy()
        else:
            condition1_df = condition1_df.drop(columns=[group_col])
            condition0_df = condition0_df.drop(columns=[group_col])
            missing_group = pd.isna(groups)
            if missing_group.any():
                groups = groups.astype(object)
                groups[missing_group] = [
                    f"solo_{s}" for s in subject_ids[missing_group]
                ]

        condition1_df, condition0_df, keep_mask, dropped_summary = (
            self._handle_missing_data(
                condition1_df,
                condition0_df,
                missing_threshold,
                verbose=verbose,
            )
        )
        self.dropped_summary = dropped_summary
        self.subject_ids = np.asarray(subject_ids)[keep_mask]
        self.groups = np.asarray(groups)[keep_mask]

        self.covariate_cols = list(covariate_cols or [])
        missing_covars = [
            c for c in self.covariate_cols if c not in condition1_df.columns
        ]
        if missing_covars:
            msg = (
                f"covariate_cols {missing_covars} not found in feature columns "
                f"after missing-data handling."
            )
            raise ValueError(msg)
        self.feature_cols = [
            c for c in condition1_df.columns if c not in self.covariate_cols
        ]
        self.feature_names = np.asarray(self.feature_cols, dtype=object)
        self.target_labels = {"condition": [0, 1]}

        self.condition1 = condition1_df
        self.condition0 = condition0_df

        # --- Group-level train/test split ---
        train_idx, test_idx = group_train_test_split(
            self.groups, test_size=test_size, random_state=random_state,
        )
        self.split = np.where(
            np.isin(np.arange(len(self.subject_ids)), test_idx), "test", "train",
        )

        self.X_train, self.y_train, self.subjects_train, self.groups_train = (
            self._stack(train_idx)
        )
        self.X_test, self.y_test, self.subjects_test, self.groups_test = (
            self._stack(test_idx)
        )

    def _stack(
        self, idx: np.ndarray,
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """
        Stack condition-1 then condition-0 rows for the given subjects.

        Parameters
        ----------
        idx : np.ndarray
            Subject positions to include.

        Returns
        -------
        X : pd.DataFrame
            Stacked rows, condition 1 then condition 0.
        y : np.ndarray
            Labels: 1 for condition-1 rows, 0 for condition-0 rows.
        subjects : np.ndarray
            Subject ID of each row.
        groups : np.ndarray
            Group label of each row.
        """
        X = pd.concat(
            [self.condition1.iloc[idx], self.condition0.iloc[idx]],
            ignore_index=True,
        )
        n = len(idx)
        y = np.array([1] * n + [0] * n)
        subjects = np.concatenate([self.subject_ids[idx]] * 2)
        groups = np.concatenate([self.groups[idx]] * 2)
        return X, y, subjects, groups

    @staticmethod
    def _pop_paired_column(
        cond1: pd.DataFrame,
        cond0: pd.DataFrame,
        col: str | None,
        label: str,
    ) -> np.ndarray | None:
        """
        Return a column that must be identical in both DataFrames.

        Parameters
        ----------
        cond1 : pd.DataFrame
            Condition 1 DataFrame.
        cond0 : pd.DataFrame
            Condition 0 DataFrame.
        col : str or None
            Column name, or None.
        label : str
            Name used in the error message for mismatched values.

        Returns
        -------
        np.ndarray or None
            The column's values, or None if *col* is None.

        Raises
        ------
        ValueError
            If the column is missing from either DataFrame or the values
            differ between them.
        """
        if col is None:
            return None
        for name, df in (("condition1_df", cond1), ("condition0_df", cond0)):
            if col not in df.columns:
                msg = f"'{col}' not found in {name}"
                raise ValueError(msg)
        values1 = cond1[col].to_numpy()
        values0 = cond0[col].to_numpy()
        if not pd.Series(values1).equals(pd.Series(values0)):
            msg = f"{label} do not match between condition1_df and condition0_df"
            raise ValueError(msg)
        return values1

    @staticmethod
    def _handle_missing_data(
        cond1: pd.DataFrame,
        cond0: pd.DataFrame,
        missing_threshold: float,
        *,
        verbose: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
        """
        Handle missing data for paired condition DataFrames.

        Drops columns that are entirely missing or exceed the missing threshold
        (computed on the combined data), then drops subjects where either
        condition has remaining NaNs to keep pairing intact.

        Parameters
        ----------
        cond1 : pd.DataFrame
            Condition 1 features.
        cond0 : pd.DataFrame
            Condition 0 features.
        missing_threshold : float
            Threshold for dropping columns.
        verbose : bool
            Whether to log information.

        Returns
        -------
        cond1_clean : pd.DataFrame
            Cleaned condition 1 DataFrame.
        cond0_clean : pd.DataFrame
            Cleaned condition 0 DataFrame.
        keep_mask : np.ndarray
            Boolean mask of the subjects kept.
        dropped_summary : dict
            Summary with keys ``all_missing_cols``, ``high_missing_cols``,
            and ``subjects_dropped``.
        """
        combined = pd.concat([cond1, cond0], ignore_index=True)
        all_missing = combined.columns[combined.isna().all()]
        cond1 = cond1.drop(columns=all_missing)
        cond0 = cond0.drop(columns=all_missing)

        combined = pd.concat([cond1, cond0], ignore_index=True)
        missing_pct = combined.isna().mean()
        high_missing = missing_pct[missing_pct > missing_threshold].index
        cond1 = cond1.drop(columns=high_missing)
        cond0 = cond0.drop(columns=high_missing)

        has_nan = cond1.isna().any(axis=1) | cond0.isna().any(axis=1)
        keep_mask = ~has_nan.to_numpy()

        cond1 = cond1.loc[keep_mask].reset_index(drop=True)
        cond0 = cond0.loc[keep_mask].reset_index(drop=True)
        dropped_summary = {
            "all_missing_cols": list(all_missing),
            "high_missing_cols": list(high_missing),
            "subjects_dropped": int((~keep_mask).sum()),
        }

        if verbose:
            logger.info(
                "Original subjects: %d, after cleaning: %d",
                len(keep_mask),
                int(keep_mask.sum()),
            )
            if dropped_summary["all_missing_cols"]:
                logger.info(
                    "All-missing columns dropped: %s",
                    dropped_summary["all_missing_cols"],
                )
            if dropped_summary["high_missing_cols"]:
                logger.info(
                    "High-missing columns dropped: %s",
                    dropped_summary["high_missing_cols"],
                )
            if dropped_summary["subjects_dropped"] > 0:
                logger.info(
                    "Subjects dropped: %d",
                    dropped_summary["subjects_dropped"],
                )

        return cond1, cond0, keep_mask, dropped_summary
