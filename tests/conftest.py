import os
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


@pytest.fixture
def blocks():
    """Three well separated groups of rows and two groups of columns."""
    rng = np.random.RandomState(0)
    row_means = np.repeat([0.0, 10.0, 30.0], [5, 3, 2])
    col_shift = np.repeat([0.0, 2.0], [3, 3])
    X = row_means[:, None] + col_shift[None, :] + rng.rand(10, 6) * 0.1
    perm = rng.permutation(10)
    return X[perm], row_means[perm]


@pytest.fixture
def rng():
    return np.random.RandomState(42)
