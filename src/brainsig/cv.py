"""
Group-aware data splitting that reproduces BPt's grouped splits.

``brain_signature`` keeps every member of a group (a family, or a participant
when families are unknown) on one side of every split: the train/test split,
the outer cross-validation, and the inner hyperparameter-search
cross-validation. These helpers reproduce BPt's group logic in plain
scikit-learn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.model_selection import BaseCrossValidator, GroupShuffleSplit, KFold

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike

class GroupedKFold(BaseCrossValidator):
    """
    K-fold cross-validation over unique groups, with shuffling.

    Runs a shuffled ``KFold`` over the unique group labels and assigns each
    row to the fold of its group, exactly as BPt's ``CV(groups=...)`` does.
    Unlike scikit-learn's ``GroupKFold``, folds are not balanced by row count,
    which BPt assumes is acceptable because groups are roughly equal in size.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds. Must be at least 2.
    random_state : int | None, default=None
        Seed for shuffling the groups.
    """

    def __init__(self, n_splits: int = 5, random_state: int | None = None) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(
        self, X: object = None, y: object = None, groups: object = None,  # noqa: ARG002
    ) -> int:
        """
        Return the number of splits.

        Parameters
        ----------
        X : object, default=None
            Ignored; present for scikit-learn API compatibility.
        y : object, default=None
            Ignored; present for scikit-learn API compatibility.
        groups : object, default=None
            Ignored; present for scikit-learn API compatibility.

        Returns
        -------
        int
            The number of folds.
        """
        return self.n_splits

    def split(
        self, X: ArrayLike, y: object = None, groups: ArrayLike | None = None,  # noqa: ARG002
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test row indices, keeping each group in one fold.

        Parameters
        ----------
        X : ArrayLike
            Data to split, shape ``(n_samples, n_features)``; only its length
            is used.
        y : object, default=None
            Ignored; present for scikit-learn API compatibility.
        groups : ArrayLike | None, default=None
            Group label of each row, shape ``(n_samples,)``. Required.

        Yields
        ------
        train : np.ndarray
            Row indices of the training rows for this fold.
        test : np.ndarray
            Row indices of the held-out rows for this fold.

        Raises
        ------
        ValueError
            If *groups* is None or has fewer unique values than ``n_splits``.
        """
        if groups is None:
            msg = "GroupedKFold requires the 'groups' argument."
            raise ValueError(msg)
        groups = np.asarray(groups)
        unique_groups = np.unique(groups)
        if len(unique_groups) < self.n_splits:
            msg = (
                f"Cannot make {self.n_splits} folds from "
                f"{len(unique_groups)} groups."
            )
            raise ValueError(msg)

        kfold = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state,
        )
        for _, test_g in kfold.split(unique_groups):
            test_mask = np.isin(groups, unique_groups[test_g])
            yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)

    def _iter_test_indices(
        self, X: object = None, y: object = None, groups: object = None,
    ) -> Iterator[np.ndarray]:
        for _, test in self.split(X, y, groups):
            yield test


def group_train_test_split(
    groups: np.ndarray,
    test_size: float,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split row positions into train and test sets, keeping groups intact.

    Uses ``GroupShuffleSplit``, as BPt's ``set_test_split`` does when a group
    strategy is given. *test_size* is the proportion of groups, not rows.

    Parameters
    ----------
    groups : np.ndarray
        Group label of each row.
    test_size : float
        Proportion of groups to hold out. ``0`` puts every row in training.
    random_state : int | None, default=None
        Seed for the split.

    Returns
    -------
    train_idx : np.ndarray
        Sorted row positions in the training set.
    test_idx : np.ndarray
        Sorted row positions in the test set.
    """
    n = len(groups)
    if test_size == 0:
        return np.arange(n), np.array([], dtype=int)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state,
    )
    train_idx, test_idx = next(splitter.split(np.zeros(n), groups=groups))
    return np.sort(train_idx), np.sort(test_idx)
