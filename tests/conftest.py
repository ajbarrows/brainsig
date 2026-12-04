"""Shared fixtures: paired-condition data with families and covariates."""

import pytest
from paired_data import make_paired_dfs

from brainsig.model import NeuralSignature
from brainsig.neural_dataset import NeuralSignatureDataset


@pytest.fixture
def paired_dfs_cov():
    """Paired DataFrames with subject_id, family, site and age columns."""
    return make_paired_dfs()


@pytest.fixture
def neural_dataset(paired_dfs_cov):
    """NeuralSignatureDataset with family groups and site/age covariates."""
    cond1, cond0 = paired_dfs_cov
    return NeuralSignatureDataset(
        cond1,
        cond0,
        subject_id_col="subject_id",
        covariate_cols=["site", "age"],
        group_col="family",
        random_state=0,
        verbose=False,
    )


@pytest.fixture(scope="session")
def fitted():
    """A cross-validated and fitted NeuralSignature (small search), with its dataset."""
    cond1, cond0 = make_paired_dfs()
    ds = NeuralSignatureDataset(
        cond1,
        cond0,
        subject_id_col="subject_id",
        covariate_cols=["site", "age"],
        group_col="family",
        random_state=0,
        verbose=False,
    )
    sig = NeuralSignature(
        inner_folds=2, outer_folds=3, n_iter=3, n_jobs=1, random_state=0,
    )
    sig.cross_validate(ds)
    sig.fit(ds)
    return sig, ds
