"""
Pure-NumPy agglomerative hierarchical clustering.

This module replaces the parts of ``scipy.cluster.hierarchy`` that nheatmap
needs, so that the package only depends on numpy and matplotlib.  The linkage
matrices produced here follow the scipy format, so they can still be passed to
scipy functions (e.g. ``scipy.cluster.hierarchy.fcluster``) when scipy is
installed:

    Z[i] = [cluster_a, cluster_b, distance, n_observations]

where clusters ``< n`` are original observations and cluster ``n + i`` is the
cluster formed at row ``i``.

Algorithms
----------
* single, complete, average, weighted and ward use the nearest-neighbour chain
  algorithm (O(n^2) time), vectorised over rows.
* centroid and median use the generic algorithm with a cached nearest
  neighbour per row.
* optimal leaf ordering follows Bar-Joseph et al. (2001), with every min-plus
  product vectorised.
"""
import warnings

import numpy as np

__all__ = ['METHODS', 'METRICS', 'pairwise_distances', 'linkage',
           'optimal_leaf_ordering', 'leaves_list', 'dendrogram',
           'cut_tree', 'fcluster']

METHODS = ('single', 'complete', 'average', 'weighted', 'centroid',
           'median', 'ward')
_EUCLIDEAN_METHODS = ('centroid', 'median', 'ward')
_REDUCIBLE_METHODS = ('single', 'complete', 'average', 'weighted', 'ward')
METRICS = ('euclidean', 'sqeuclidean', 'cityblock', 'manhattan',
           'chebyshev', 'minkowski', 'cosine', 'correlation', 'canberra',
           'braycurtis', 'hamming', 'jaccard')

# Default palette used to colour dendrogram clusters below a threshold
# (identical to scipy's default).
LINK_COLORS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9')

# Upper bound on the number of float64 elements materialised at once by
# chunked computations (~64 MB).
_CHUNK_ELEMENTS = 8_000_000
# Elements per tile of the element-wise metrics: small enough for the
# temporaries to stay in the CPU cache.
_TILE_ELEMENTS = 100_000
# Warn about the memory use above this number of observations.
_WARN_N = 20_000


# --------------------------------------------------------------------------
# Pairwise distances
# --------------------------------------------------------------------------
def _chunked(X, func):
    """Fill a symmetric distance matrix tile by tile (upper triangle only)
    with ``func(X[i:j, None, :], X[None, k:l, :])``."""
    n, d = X.shape
    out = np.empty((n, n), dtype=float)
    step = max(1, int(np.sqrt(_TILE_ELEMENTS / max(1, d))))
    for i in range(0, n, step):
        for j in range(i, n, step):
            tile = func(X[i:i + step, None, :], X[None, j:j + step, :])
            out[i:i + step, j:j + step] = tile
            if j > i:
                out[j:j + step, i:i + step] = tile.T
    return out


def _symmetrize(D, step=512):
    """``D = minimum(D, D.T)`` in place."""
    n = D.shape[0]
    for i in range(0, n, step):
        for j in range(i, n, step):
            low = np.minimum(D[i:i + step, j:j + step],
                             D[j:j + step, i:i + step].T)
            D[i:i + step, j:j + step] = low
            D[j:j + step, i:i + step] = low.T
    return D


def _cosine_from_unit(U):
    D = U @ U.T
    np.subtract(1.0, D, out=D)
    return np.clip(D, 0.0, 2.0, out=D)


def _unit_rows(X, what):
    norms = np.linalg.norm(X, axis=1)
    if np.any(norms == 0):
        raise ValueError('The {} distance is undefined for observations whose '
                         'values are all zero{}.'.format(
                             what, '' if what == 'cosine'
                             else ' after centring (constant observations)'))
    return X / norms[:, None]


def pairwise_distances(X, metric='euclidean', p=2):
    """
    Compute the square matrix of pairwise distances between rows of ``X``.

    Parameters
    ----------
    X : array-like, shape (n, d)
    metric : str or callable, optional
        One of ``METRICS`` or a function ``f(u, v) -> float``.
        Defaults to 'euclidean'.
    p : float, optional
        The order of the Minkowski distance.

    Returns
    -------
    D : numpy.ndarray, shape (n, n)
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError('X must be a 2-dimensional array.')
    n = X.shape[0]
    if callable(metric):
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = metric(X[i], X[j])
        return D
    metric = str(metric).lower()
    if metric in ('euclidean', 'sqeuclidean'):
        # Centring improves precision of the Gram-matrix expansion without
        # changing any distance.
        Xc = X - X.mean(axis=0)
        sq = np.einsum('ij,ij->i', Xc, Xc)
        D = Xc @ Xc.T
        # In place, row block by row block, to hold a single n x n matrix.
        for i in range(0, n, 256):
            D[i:i + 256] = (sq[i:i + 256, None] + sq[None, :]
                            - 2.0 * D[i:i + 256])
        np.maximum(D, 0.0, out=D)
        if metric == 'euclidean':
            np.sqrt(D, out=D)
    elif metric in ('cityblock', 'manhattan'):
        D = _chunked(X, lambda a, b: np.abs(a - b).sum(axis=-1))
    elif metric == 'chebyshev':
        D = _chunked(X, lambda a, b: np.abs(a - b).max(axis=-1))
    elif metric == 'minkowski':
        D = _chunked(X, lambda a, b: (np.abs(a - b) ** p).sum(axis=-1)
                     ** (1.0 / p))
    elif metric == 'cosine':
        D = _cosine_from_unit(_unit_rows(X, 'cosine'))
    elif metric == 'correlation':
        D = _cosine_from_unit(_unit_rows(X - X.mean(axis=1, keepdims=True),
                                         'correlation'))
    elif metric == 'canberra':
        def _canberra(a, b):
            num = np.abs(a - b)
            den = np.abs(a) + np.abs(b)
            # both are zero where den is zero
            den[den == 0] = 1.0
            num /= den
            return num.sum(axis=-1)
        D = _chunked(X, _canberra)
    elif metric == 'braycurtis':
        def _braycurtis(a, b):
            num = np.abs(a - b).sum(axis=-1)
            den = np.abs(a + b).sum(axis=-1)
            with np.errstate(invalid='ignore', divide='ignore'):
                return np.where(den > 0, num / np.where(den > 0, den, 1),
                                0.0)
        D = _chunked(X, _braycurtis)
    elif metric == 'hamming':
        D = _chunked(X, lambda a, b: (a != b).mean(axis=-1))
    elif metric == 'jaccard':
        B = X != 0

        def _jaccard(a, b):
            either = (a | b).sum(axis=-1)
            diff = ((a != b) & (a | b)).sum(axis=-1)
            with np.errstate(invalid='ignore', divide='ignore'):
                return np.where(either > 0,
                                diff / np.where(either > 0, either, 1), 0.0)
        D = _chunked(B, _jaccard)
    else:
        raise ValueError('Unknown metric {!r}. Available metrics: {}.'.format(
            metric, ', '.join(METRICS)))
    np.fill_diagonal(D, 0.0)
    # Enforce exact symmetry (Gram-matrix products may differ in the last ulp).
    return _symmetrize(D)


# --------------------------------------------------------------------------
# Linkage
# --------------------------------------------------------------------------
def _update(method, dx, dy, dxy, nx, ny, ni):
    """Lance-Williams update: distance from (x u y) to clusters ``i``."""
    if method == 'single':
        return np.minimum(dx, dy)
    if method == 'complete':
        return np.maximum(dx, dy)
    if method == 'average':
        return (nx * dx + ny * dy) / (nx + ny)
    if method == 'weighted':
        return 0.5 * (dx + dy)
    if method == 'ward':
        t = 1.0 / (nx + ny + ni)
        v = ((ni + nx) * t * dx * dx + (ni + ny) * t * dy * dy
             - ni * t * dxy * dxy)
        return np.sqrt(np.maximum(v, 0.0))
    if method == 'centroid':
        v = ((nx * dx * dx + ny * dy * dy) - nx * ny * dxy * dxy / (nx + ny)) \
            / (nx + ny)
        return np.sqrt(np.maximum(v, 0.0))
    if method == 'median':
        v = 0.5 * (dx * dx + dy * dy) - 0.25 * dxy * dxy
        return np.sqrt(np.maximum(v, 0.0))
    raise ValueError('Unknown method {!r}'.format(method))


def _merge(D, size, x, y, dxy, method):
    """Merge cluster ``x`` into slot ``y`` and update ``D`` in place."""
    nx, ny = size[x], size[y]
    size[x] = 0
    idx = np.flatnonzero(size)
    idx = idx[idx != y]
    if idx.size:
        new = _update(method, D[x, idx], D[y, idx], dxy, nx, ny, size[idx])
        D[y, idx] = new
        D[idx, y] = new
    D[x, :] = np.inf
    D[:, x] = np.inf
    size[y] = nx + ny
    return idx


def _nn_chain(D, method):
    n = D.shape[0]
    size = np.ones(n)
    Z = np.empty((n - 1, 4))
    chain = []
    for k in range(n - 1):
        if not chain:
            chain.append(int(np.flatnonzero(size)[0]))
        while True:
            x = chain[-1]
            row = D[x]
            y = int(np.argmin(row))
            dmin = row[y]
            if len(chain) > 1:
                prev = chain[-2]
                # Keep the previous chain element on ties (as scipy does).
                if row[prev] <= dmin:
                    y, dmin = prev, row[prev]
                    break
            chain.append(y)
        del chain[-2:]
        if x > y:
            x, y = y, x
        Z[k] = (x, y, dmin, size[x] + size[y])
        _merge(D, size, x, y, dmin, method)
    order = np.argsort(Z[:, 2], kind='mergesort')
    return Z[order]


def _generic(D, method):
    """Generic algorithm (Muellner 2011) for non-reducible methods.

    ``nnd[i]`` is a lower bound on the distance from row ``i`` to its nearest
    neighbour; it is exact unless ``stale[i]``. Stale rows are only
    recomputed when they reach the front of the queue.
    """
    n = D.shape[0]
    size = np.ones(n)
    ids = np.arange(n)  # local slot -> original slot
    Z = np.empty((n - 1, 4))
    nn = np.argmin(D, axis=1)
    nnd = D[np.arange(n), nn]
    stale = np.zeros(n, dtype=bool)
    for k in range(n - 1):
        m = D.shape[0]
        if m > 256 and 2 * (n - k) < m:
            # Compact the working matrix to the active clusters so that the
            # nearest-neighbour searches scan fewer columns.
            keep = np.flatnonzero(size)
            inv = np.full(m, -1, dtype=np.intp)
            inv[keep] = np.arange(keep.size)
            D = D[np.ix_(keep, keep)]
            size, ids, nnd, stale = size[keep], ids[keep], nnd[keep], \
                stale[keep]
            nn = inv[nn[keep]]
        while True:
            x = int(np.argmin(nnd))
            if not stale[x]:
                break
            nn[x] = np.argmin(D[x])
            nnd[x] = D[x, nn[x]]
            stale[x] = False
        y = int(nn[x])
        dmin = nnd[x]
        if x > y:
            x, y = y, x
        Z[k] = (ids[x], ids[y], dmin, size[x] + size[y])
        idx = _merge(D, size, x, y, dmin, method)
        nnd[x] = np.inf
        stale[x] = False
        nn[y] = np.argmin(D[y])
        nnd[y] = D[y, nn[y]]
        stale[y] = False
        if idx.size:
            dy = D[y, idx]
            pointed = (nn[idx] == x) | (nn[idx] == y)
            # A row whose new distance to y is below its (lower-bound)
            # nearest-neighbour distance now has y as its exact neighbour.
            closer = dy <= nnd[idx]
            closer &= pointed | (dy < nnd[idx])
            hit = idx[closer]
            nn[hit] = y
            nnd[hit] = dy[closer]
            stale[hit] = False
            # Rows that pointed at x or y keep their old distance as a lower
            # bound and are recomputed lazily.
            stale[idx[pointed & ~closer]] = True
    return Z


def _label(Z, n):
    """Convert slot indices to scipy cluster ids (union-find), in place."""
    parent = np.arange(2 * n - 1)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for i in range(n - 1):
        a, b = find(int(Z[i, 0])), find(int(Z[i, 1]))
        Z[i, 0], Z[i, 1] = (a, b) if a < b else (b, a)
        parent[a] = parent[b] = n + i
    return Z


def linkage(X, method='average', metric='euclidean', optimal_ordering=False,
            distances=None):
    """
    Perform agglomerative hierarchical clustering on the rows of ``X``.

    Parameters
    ----------
    X : array-like, shape (n, d)
        Observations to cluster. Ignored if ``distances`` is given.
    method : str, optional
        One of 'single', 'complete', 'average', 'weighted', 'centroid',
        'median' or 'ward'. Defaults to 'average'.
    metric : str or callable, optional
        Distance metric, see :func:`pairwise_distances`. Methods 'centroid',
        'median' and 'ward' require 'euclidean'.
    optimal_ordering : bool, optional
        Reorder the tree so that the distance between successive leaves is
        minimal. Slower, but gives a more intuitive heatmap.
    distances : array-like, shape (n, n), optional
        A precomputed square distance matrix.

    Returns
    -------
    Z : numpy.ndarray, shape (n - 1, 4)
        Linkage matrix in scipy format.
    """
    method = str(method).lower()
    if method not in METHODS:
        raise ValueError('Unknown method {!r}. Available methods: {}.'.format(
            method, ', '.join(METHODS)))
    if distances is None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError('X must be a 2-dimensional array.')
        if not np.all(np.isfinite(X)):
            raise ValueError('The data contains NaN or infinite values, which '
                             'cannot be clustered. Impute or remove them '
                             'first.')
        if (method in _EUCLIDEAN_METHODS and not callable(metric)
                and str(metric).lower() != 'euclidean'):
            raise ValueError("Method {!r} requires the distance metric to be "
                             "'euclidean'.".format(method))
        n = X.shape[0]
        if n > _WARN_N:
            warnings.warn('Clustering {} observations needs about {:.0f} GB '
                          'of memory.'.format(
                              n, (1 + bool(optimal_ordering)) * 8e-9 * n * n),
                          stacklevel=2)
        D = pairwise_distances(X, metric)
    else:
        D = np.array(distances, dtype=float)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError('distances must be a square matrix.')
        if not np.allclose(D, D.T, equal_nan=True):
            raise ValueError('distances must be symmetric.')
    n = D.shape[0]
    if n < 2:
        return np.zeros((0, 4))
    if not np.all(np.isfinite(D)):
        raise ValueError('The distance matrix contains NaN or infinite '
                         'values.')
    # The clustering overwrites its input; D is only needed afterwards for
    # the leaf ordering.
    work = D.copy() if optimal_ordering else D
    np.fill_diagonal(work, np.inf)
    if method in _REDUCIBLE_METHODS:
        Z = _nn_chain(work, method)
    else:
        Z = _generic(work, method)
    _label(Z, n)
    if optimal_ordering:
        Z = optimal_leaf_ordering(Z, D)
    return Z


# --------------------------------------------------------------------------
# Optimal leaf ordering
# --------------------------------------------------------------------------
def _minplus(A, B):
    """Min-plus matrix product ``C[i, k] = min_j A[i, j] + B[j, k]``."""
    p, q = A.shape
    r = B.shape[1]
    if p * q * r <= _CHUNK_ELEMENTS:
        return (A[:, :, None] + B[None, :, :]).min(axis=1)
    smallest = min(p, q, r)
    if smallest == q:
        out = A[:, 0, None] + B[None, 0, :]
        for j in range(1, q):
            np.minimum(out, A[:, j, None] + B[None, j, :], out=out)
        return out
    if smallest == p:
        return np.stack([(A[i][:, None] + B).min(axis=0) for i in range(p)])
    return np.stack([(A + B[:, k][None, :]).min(axis=1) for k in range(r)],
                    axis=1)


def _check_linkage(Z):
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != 4:
        raise ValueError('Linkage matrix must have shape (n - 1, 4).')
    return Z


def _check_tree(Z, n):
    """Validate a user-supplied linkage matrix of ``n`` observations."""
    Z = _check_linkage(Z)
    if Z.shape[0] != n - 1:
        raise ValueError('The linkage matrix describes {} observations but '
                         'there are {}.'.format(Z.shape[0] + 1, n))
    children = Z[:, :2]
    if (not np.array_equal(np.sort(children, axis=None),
                           np.arange(2 * n - 2))
            or np.any(children.max(axis=1, initial=0)
                      >= n + np.arange(n - 1))):
        raise ValueError('Not a valid linkage matrix (every cluster must be '
                         'merged exactly once, after it is formed).')
    return Z


def optimal_leaf_ordering(Z, D):
    """
    Reorder the children of each node of ``Z`` so that the sum of distances
    between adjacent leaves is minimal (Bar-Joseph et al., 2001).

    Parameters
    ----------
    Z : array-like
        Linkage matrix.
    D : array-like, shape (n, n)
        Square distance matrix used to build ``Z``.

    Returns
    -------
    Z : numpy.ndarray
        A copy of ``Z`` with the children of some nodes swapped.
    """
    Z = _check_linkage(Z).copy()
    D = np.asarray(D, dtype=float)
    n = Z.shape[0] + 1
    if n < 3:
        return Z
    children = Z[:, :2].astype(np.intp)
    order = np.asarray(leaves_list(Z))
    pos = np.empty(n, dtype=np.intp)
    pos[order] = np.arange(n)
    # Each subtree occupies a contiguous range [start, end) of ``order``.
    start = np.empty(2 * n - 1, dtype=np.intp)
    end = np.empty(2 * n - 1, dtype=np.intp)
    start[:n] = pos
    end[:n] = pos + 1
    for i in range(n - 1):
        a, b = children[i]
        start[n + i] = min(start[a], start[b])
        end[n + i] = max(end[a], end[b])

    def leaves(v):
        return order[start[v]:end[v]]

    def halves(v):
        """(part, opposite part) pairs; a leaf is its own opposite."""
        if v < n:
            return [(np.array([v]), np.array([v]))]
        a, b = children[v - n]
        return [(leaves(a), leaves(b)), (leaves(b), leaves(a))]

    M = np.zeros((n, n))
    for i in range(n - 1):
        a, b = children[i]
        for U, Uo in halves(a):
            for W, Wo in halves(b):
                T = _minplus(M[np.ix_(U, Uo)], D[np.ix_(Uo, Wo)])
                R = _minplus(T, M[np.ix_(Wo, W)])
                M[np.ix_(U, W)] = R
                M[np.ix_(W, U)] = R.T

    def opposite(v, u):
        """Leaves of ``v`` on the other side of leaf ``u``."""
        if v < n:
            return np.array([v])
        a, b = children[v - n]
        return leaves(b) if start[a] <= pos[u] < end[a] else leaves(a)

    root = 2 * n - 2
    a, b = children[root - n]
    A, B = leaves(a), leaves(b)
    sub = M[np.ix_(A, B)]
    iu, iw = np.unravel_index(np.argmin(sub), sub.shape)
    stack = [(root, A[iu], B[iw])]
    while stack:
        v, u, w = stack.pop()
        if v < n:
            continue
        a, b = children[v - n]
        if not (start[a] <= pos[u] < end[a]):
            a, b = b, a
            Z[v - n, 0], Z[v - n, 1] = Z[v - n, 1], Z[v - n, 0]
        Mo, Ko = opposite(a, u), opposite(b, w)
        cost = (M[u, Mo][:, None] + D[np.ix_(Mo, Ko)] + M[Ko, w][None, :])
        im, ik = np.unravel_index(np.argmin(cost), cost.shape)
        stack.append((a, u, Mo[im]))
        stack.append((b, Ko[ik], w))
    return Z


# --------------------------------------------------------------------------
# Dendrogram
# --------------------------------------------------------------------------
def _ordered_children(Z, v, n, count_sort, distance_sort):
    """Return the children of node ``v`` in plotting order (as scipy)."""
    a, b = int(Z[v - n, 0]), int(Z[v - n, 1])
    na = Z[a - n, 3] if a >= n else 1
    nb = Z[b - n, 3] if b >= n else 1
    da = Z[a - n, 2] if a >= n else 0.0
    db = Z[b - n, 2] if b >= n else 0.0
    if count_sort == 'ascending' or count_sort is True:
        return (b, a) if na > nb else (a, b)
    if count_sort == 'descending':
        return (a, b) if na > nb else (b, a)
    if distance_sort == 'ascending' or distance_sort is True:
        return (b, a) if da > db else (a, b)
    if distance_sort == 'descending':
        return (a, b) if da > db else (b, a)
    return a, b


def leaves_list(Z, count_sort=False, distance_sort=False):
    """
    Return the leaf order of the dendrogram defined by ``Z``.

    ``count_sort`` and ``distance_sort`` follow the semantics of
    ``scipy.cluster.hierarchy.dendrogram``.
    """
    Z = _check_linkage(Z)
    n = Z.shape[0] + 1
    if n == 1:
        return [0]
    out = []
    stack = [2 * n - 2]
    while stack:
        v = stack.pop()
        if v < n:
            out.append(v)
            continue
        a, b = _ordered_children(Z, v, n, count_sort, distance_sort)
        stack.append(b)
        stack.append(a)
    return out


def dendrogram(Z, positions=None, count_sort=False, distance_sort=False,
               color_threshold=None, above_threshold_color='C0',
               link_color_func=None, colors=None, labels=None):
    """
    Compute the coordinates of a dendrogram without plotting it.

    The returned dictionary mirrors the output of
    ``scipy.cluster.hierarchy.dendrogram`` (keys 'icoord', 'dcoord',
    'leaves', 'ivl', 'color_list' and 'leaves_color_list'), and the link
    colours follow the same rules.

    Parameters
    ----------
    Z : array-like
        Linkage matrix.
    positions : array-like, optional
        Coordinate of each leaf slot, from the first plotted leaf to the last.
        Defaults to scipy's convention ``5, 15, 25, ...``.
    count_sort, distance_sort : bool or str, optional
        Child ordering rules, see ``scipy.cluster.hierarchy.dendrogram``.
    color_threshold : float or 'default', optional
        Links below this height are coloured by cluster, links at or above it
        use ``above_threshold_color``. 'default' is ``0.7 * max(Z[:, 2])``.
        If None, every link uses ``above_threshold_color``.
    above_threshold_color : color, optional
        Defaults to 'C0'.
    link_color_func : callable, optional
        ``f(node_id) -> color`` overriding the colour of each link.
    colors : sequence of colors, optional
        Palette used for clusters below ``color_threshold``.
    labels : sequence, optional
        Labels of the original observations, used for 'ivl'.
    """
    Z = _check_linkage(Z)
    n = Z.shape[0] + 1
    if positions is None:
        positions = 10.0 * np.arange(n) + 5.0
    positions = np.asarray(positions, dtype=float)
    if len(positions) != n:
        raise ValueError('positions must have one entry per leaf.')
    palette = list(colors) if colors is not None else list(LINK_COLORS)
    if isinstance(color_threshold, str):
        if color_threshold != 'default':
            raise ValueError("color_threshold must be a number, None or "
                             "'default'.")
        color_threshold = 0.7 * Z[:, 2].max() if n > 1 else 0.0
    if color_threshold is None:
        color_threshold = -np.inf

    icoord, dcoord, leaves, color_list = [], [], [], []
    leaf_color = {}
    # Iterative emulation of scipy's recursion: the colour of a link is
    # decided after its left subtree is visited and before its right one.
    coord, height = {}, {}
    state = {'below': False, 'current': 0}
    stack = [(2 * n - 2, 0, None)] if n > 1 else []
    if n == 1:
        leaves.append(0)
    while stack:
        v, stage, c = stack.pop()
        if v < n:
            coord[v] = positions[len(leaves)]
            height[v] = 0.0
            leaves.append(v)
            continue
        a, b = _ordered_children(Z, v, n, count_sort, distance_sort)
        if stage == 0:
            stack.append((v, 1, None))
            stack.append((a, 0, None))
        elif stage == 1:
            h = Z[v - n, 2]
            if h >= color_threshold or color_threshold <= 0:
                c = above_threshold_color
                if state['below']:
                    state['current'] = (state['current'] + 1) % len(palette)
                state['below'] = False
            else:
                state['below'] = True
                c = palette[state['current']]
            stack.append((v, 2, c))
            stack.append((b, 0, None))
        else:
            h = Z[v - n, 2]
            icoord.append([coord[a], coord[a], coord[b], coord[b]])
            dcoord.append([height[a], h, h, height[b]])
            if link_color_func is not None:
                c = link_color_func(int(v))
            color_list.append(c)
            for child in (a, b):
                if child < n:
                    leaf_color[child] = c
            coord[v] = 0.5 * (coord[a] + coord[b])
            height[v] = h
    result = {'icoord': icoord, 'dcoord': dcoord, 'leaves': leaves,
              'color_list': color_list,
              'leaves_color_list': [leaf_color.get(v, above_threshold_color)
                                    for v in leaves]}
    if labels is not None:
        labels = list(labels)
        result['ivl'] = [labels[i] for i in leaves]
    else:
        result['ivl'] = [str(i) for i in leaves]
    return result


# --------------------------------------------------------------------------
# Flat clusters
# --------------------------------------------------------------------------
def _flat_labels(Z, merge_mask, order=None):
    """Union the merges selected by ``merge_mask``; return labels 1..k.

    Labels are numbered by order of first appearance along ``order``
    (defaults to the dendrogram leaf order) so that, on a clustered heatmap,
    cluster 1 is the first group displayed.
    """
    n = Z.shape[0] + 1
    parent = np.arange(2 * n - 1)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for i in np.flatnonzero(merge_mask):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        parent[find(a)] = n + i
        parent[find(b)] = n + i
    roots = np.array([find(i) for i in range(n)])
    if order is None:
        order = leaves_list(Z)
    labels = np.zeros(n, dtype=int)
    mapping = {}
    for leaf in order:
        r = roots[leaf]
        if r not in mapping:
            mapping[r] = len(mapping) + 1
        labels[leaf] = mapping[r]
    return labels


def cut_tree(Z, n_clusters, order=None):
    """
    Cut the tree into exactly ``n_clusters`` groups by undoing the last
    ``n_clusters - 1`` merges (equivalent to R's ``cutree(k=...)``).

    Returns an integer array of labels 1..n_clusters, numbered in the order
    in which the groups appear along ``order`` (defaults to the dendrogram
    leaf order).
    """
    Z = _check_linkage(Z)
    n = Z.shape[0] + 1
    k = int(n_clusters)
    if not 1 <= k <= n:
        raise ValueError('n_clusters must be between 1 and {}.'.format(n))
    mask = np.zeros(n - 1, dtype=bool)
    mask[:n - k] = True
    return _flat_labels(Z, mask, order)


def fcluster(Z, t, criterion='maxclust', order=None):
    """
    Form flat clusters from a linkage matrix.

    Parameters
    ----------
    Z : array-like
        Linkage matrix.
    t : int or float
        Number of clusters ('maxclust') or height threshold ('distance').
    criterion : {'maxclust', 'distance'}, optional
        'maxclust' cuts the tree into exactly ``t`` clusters.
        'distance' joins observations whose cophenetic distance is ``<= t``.
    order : sequence, optional
        Leaf order used to number the clusters.

    Returns
    -------
    labels : numpy.ndarray of int, values 1..k
    """
    Z = _check_linkage(Z)
    if criterion == 'maxclust':
        return cut_tree(Z, t, order)
    if criterion == 'distance':
        n = Z.shape[0] + 1
        # Use the maximum height within each subtree so that non-monotonic
        # trees (centroid / median) are cut consistently.
        sub_max = np.zeros(2 * n - 1)
        for i in range(n - 1):
            a, b = int(Z[i, 0]), int(Z[i, 1])
            sub_max[n + i] = max(Z[i, 2], sub_max[a], sub_max[b])
        return _flat_labels(Z, sub_max[n:] <= t, order)
    raise ValueError("criterion must be 'maxclust' or 'distance'.")
