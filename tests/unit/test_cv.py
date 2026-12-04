"""Unit tests for group-aware splitting (brainsig.cv)."""

import numpy as np
import pytest
from sklearn.model_selection import KFold

from brainsig.cv import GroupedKFold, group_train_test_split


@pytest.fixture
def groups():
    """Forty rows in fifteen unequal groups."""
    rng = np.random.default_rng(0)
    return rng.choice([f"g{i}" for i in range(15)], size=40)


class TestGroupedKFold:
    def test_groups_never_split(self, groups):
        for train, test in GroupedKFold(5, random_state=0).split(groups, groups=groups):
            assert not set(groups[train]) & set(groups[test])

    def test_every_row_tested_once(self, groups):
        test_rows = np.concatenate(
            [t for _, t in GroupedKFold(5, random_state=0).split(groups, groups=groups)],
        )
        np.testing.assert_array_equal(np.sort(test_rows), np.arange(len(groups)))

    def test_matches_bpt_kfold_over_unique_groups(self, groups):
        unique = np.unique(groups)
        expected = [
            set(unique[t])
            for _, t in KFold(5, shuffle=True, random_state=3).split(unique)
        ]
        got = [
            set(groups[t])
            for _, t in GroupedKFold(5, random_state=3).split(groups, groups=groups)
        ]
        assert got == expected

    def test_requires_groups(self, groups):
        with pytest.raises(ValueError, match="groups"):
            next(GroupedKFold(3).split(groups))

    def test_too_few_groups(self):
        with pytest.raises(ValueError, match="Cannot make"):
            next(GroupedKFold(5).split(np.zeros(4), groups=np.array([1, 1, 2, 2])))

    def test_n_splits(self):
        assert GroupedKFold(4).get_n_splits() == 4


class TestGroupTrainTestSplit:
    def test_groups_kept_together(self, groups):
        train, test = group_train_test_split(groups, test_size=0.2, random_state=0)
        assert not set(groups[train]) & set(groups[test])
        assert len(train) + len(test) == len(groups)

    def test_reproducible(self, groups):
        a = group_train_test_split(groups, test_size=0.3, random_state=1)
        b = group_train_test_split(groups, test_size=0.3, random_state=1)
        np.testing.assert_array_equal(a[1], b[1])

    def test_zero_test_size(self, groups):
        train, test = group_train_test_split(groups, test_size=0)
        assert len(test) == 0
        assert len(train) == len(groups)
