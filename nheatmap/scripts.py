"""Helpers to generate example data."""
import numpy as np


def simulate_data(nrows=120, ncols=60, as_frame=True, random_state=None):
    """
    Simulate a log-transformed count matrix with three large blocks of
    co-expressed "genes" in three groups of "samples", plus three small
    blocks scattered over random samples.

    Parameters
    ----------
    nrows, ncols : int, optional
        Shape of the matrix. Defaults to (120, 60).
    as_frame : bool, optional
        Return a pandas DataFrame (requires pandas). If False, return
        ``(values, row_labels, col_labels)`` using numpy only.
    random_state : int or numpy.random.RandomState, optional
        Seed for reproducibility. If None, the global numpy random state is
        used (so ``np.random.seed`` works as before).
    """
    if random_state is None:
        rng = np.random.mtrand._rand
    elif isinstance(random_state, np.random.RandomState):
        rng = random_state
    else:
        rng = np.random.RandomState(random_state)
    n1, n2 = 0.9, 0.1
    lambda_1, mean2 = 0.8, 100
    noise1 = noise2 = 10
    nrow_sub = int(nrows / 3)
    ncol_len1 = int(int(ncols * n1) / 3)
    ncol_len2 = int(int(ncols * n2) / 3)
    dim1 = (nrow_sub, ncol_len1)
    dim2 = (nrow_sub, ncol_len2)

    def block(dim):
        return rng.poisson(lambda_1, dim) * mean2 + rng.random_sample(dim) \
            * noise1

    f1, f2, f3 = block(dim1), block(dim1), block(dim1)
    f4, f5, f6 = block(dim2), block(dim2), block(dim2)
    idx1 = rng.choice(np.arange(nrows), dim2[0], replace=False)
    rng.shuffle(idx1)
    idx2 = np.setdiff1d(np.arange(nrows), idx1)
    idx3 = rng.choice(idx2, dim2[0], replace=False)
    rng.shuffle(idx3)
    idx2 = np.setdiff1d(idx2, idx3)
    rng.shuffle(idx2)
    idx2 = idx2[:dim2[0]]
    D = np.zeros((nrows, ncols)) + rng.random_sample((nrows, ncols)) * noise2
    D[:dim1[0], :ncol_len1] = f1
    D[dim1[0]:2 * dim1[0], ncol_len1:2 * ncol_len1] = f2
    D[2 * dim1[0]:3 * dim1[0], 2 * ncol_len1:3 * ncol_len1] = f3
    c0 = 3 * ncol_len1
    D[idx1, c0:c0 + ncol_len2] = f4
    D[idx2, c0 + ncol_len2:c0 + 2 * ncol_len2] = f5
    D[idx3, c0 + 2 * ncol_len2:c0 + 3 * ncol_len2] = f6
    values = np.log2(D + 1)
    row_labels = ['sample ' + str(x) for x in range(1, nrows + 1)]
    col_labels = ['gene ' + str(x) for x in range(1, ncols + 1)]
    if not as_frame:
        return values, row_labels, col_labels
    try:
        import pandas as pd
    except ImportError:
        raise ImportError('simulate_data(as_frame=True) requires pandas; use '
                          'as_frame=False for numpy output.')
    return pd.DataFrame(values, index=row_labels, columns=col_labels)
