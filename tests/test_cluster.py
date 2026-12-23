import itertools

import numpy as np
import pytest

from nheatmap import cluster as C


def adjacent_cost(D, order):
    return sum(D[a, b] for a, b in zip(order[:-1], order[1:]))


# --------------------------------------------------------------------------
# Pure numpy behaviour
# --------------------------------------------------------------------------
def test_pairwise_euclidean_matches_bruteforce(rng):
    X = rng.normal(size=(15, 4))
    D = C.pairwise_distances(X)
    brute = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    np.testing.assert_allclose(D, brute, atol=1e-10)
    assert np.all(np.diag(D) == 0)
    np.testing.assert_array_equal(D, D.T)


def test_pairwise_callable_metric(rng):
    X = rng.normal(size=(6, 3))
    D = C.pairwise_distances(X, metric=lambda u, v: np.abs(u - v).sum())
    np.testing.assert_allclose(D, C.pairwise_distances(X, 'cityblock'))


@pytest.mark.parametrize('metric', ['cosine', 'correlation'])
def test_pairwise_zero_vector_raises(metric):
    X = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    if metric == 'correlation':
        X[0] = [5.0, 5.0]
    with pytest.raises(ValueError):
        C.pairwise_distances(X, metric)


def test_unknown_metric_and_method():
    X = np.eye(3)
    with pytest.raises(ValueError, match='Unknown metric'):
        C.pairwise_distances(X, 'nope')
    with pytest.raises(ValueError, match='Unknown method'):
        C.linkage(X, method='nope')


def test_ward_requires_euclidean():
    with pytest.raises(ValueError, match='euclidean'):
        C.linkage(np.eye(4), method='ward', metric='cosine')


def test_linkage_rejects_nan():
    X = np.eye(4)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        C.linkage(X)


def test_linkage_known_example():
    # 1-D points 0, 1, 5, 6, 20: single linkage merges (0,1), (2,3) at 1,
    # then the pairs at 4, then 20 at 14.
    X = np.array([[0.0], [1.0], [5.0], [6.0], [20.0]])
    Z = C.linkage(X, method='single')
    np.testing.assert_allclose(Z, [[0, 1, 1, 2], [2, 3, 1, 2],
                                   [5, 6, 4, 4], [4, 7, 14, 5]])
    assert C.leaves_list(Z) == [4, 0, 1, 2, 3]


@pytest.mark.parametrize('method', C.METHODS)
def test_linkage_structure(method, rng):
    X = rng.normal(size=(25, 3))
    Z = C.linkage(X, method=method)
    n = 25
    assert Z.shape == (n - 1, 4)
    assert Z[-1, 3] == n
    # every cluster id is used exactly once as a child
    children = Z[:, :2].ravel().astype(int)
    assert sorted(children) == list(range(2 * n - 2))
    for i, (a, b) in enumerate(Z[:, :2].astype(int)):
        assert a < n + i and b < n + i
    assert sorted(C.leaves_list(Z)) == list(range(n))


@pytest.mark.parametrize('method', ['single', 'complete', 'average',
                                    'weighted', 'ward'])
def test_monotonic_methods(method, rng):
    Z = C.linkage(rng.normal(size=(40, 5)), method=method)
    assert np.all(np.diff(Z[:, 2]) >= -1e-12)


def test_linkage_small_inputs():
    assert C.linkage(np.zeros((1, 3))).shape == (0, 4)
    Z = C.linkage(np.array([[0.0], [2.0]]))
    np.testing.assert_allclose(Z, [[0, 1, 2, 2]])
    assert C.leaves_list(Z) == [0, 1]
    assert C.leaves_list(np.zeros((0, 4))) == [0]


def test_precomputed_distances(rng):
    X = rng.normal(size=(12, 3))
    D = C.pairwise_distances(X)
    np.testing.assert_allclose(C.linkage(None, distances=D), C.linkage(X))
    with pytest.raises(ValueError):
        C.linkage(None, distances=np.zeros((3, 4)))


@pytest.mark.parametrize('method', ['single', 'average', 'complete', 'ward'])
def test_optimal_leaf_ordering_is_optimal(method):
    rng = np.random.RandomState(3)
    X = rng.normal(size=(8, 3))
    D = C.pairwise_distances(X)
    Z = C.linkage(X, method=method)
    n = len(Z) + 1
    best = np.inf
    for flips in itertools.product([0, 1], repeat=n - 1):
        Zf = Z.copy()
        for i, f in enumerate(flips):
            if f:
                Zf[i, [0, 1]] = Zf[i, [1, 0]]
        best = min(best, adjacent_cost(D, C.leaves_list(Zf)))
    Zo = C.linkage(X, method=method, optimal_ordering=True)
    assert adjacent_cost(D, C.leaves_list(Zo)) == pytest.approx(best)
    # The tree itself is unchanged: same heights and cluster memberships.
    np.testing.assert_allclose(Zo[:, 2:], Z[:, 2:])
    for k in range(1, n + 1):
        a = C.cut_tree(Z, k)
        b = C.cut_tree(Zo, k)
        assert len(set(zip(a, b))) == k


def test_optimal_leaf_ordering_large_blocks(rng):
    # Exercises the looped min-plus products.
    X = rng.normal(size=(300, 4))
    Z = C.linkage(X, optimal_ordering=True)
    assert sorted(C.leaves_list(Z)) == list(range(300))


def test_minplus_paths_agree(rng):
    for shape in [(3, 50, 7), (60, 3, 70), (70, 80, 2), (4, 5, 6)]:
        p, q, r = shape
        A, B = rng.rand(p, q), rng.rand(q, r)
        expected = (A[:, :, None] + B[None]).min(axis=1)
        old = C._CHUNK_ELEMENTS
        try:
            C._CHUNK_ELEMENTS = 1  # force the looped implementations
            np.testing.assert_allclose(C._minplus(A, B), expected)
        finally:
            C._CHUNK_ELEMENTS = old


def test_count_and_distance_sort():
    # Expected orders verified against scipy.cluster.hierarchy.dendrogram.
    X = np.array([[0.0], [0.5], [10.0], [10.2], [10.4]])
    Z = C.linkage(X, 'single')
    assert C.leaves_list(Z) == [4, 2, 3, 0, 1]
    assert C.leaves_list(Z, count_sort='ascending') == [0, 1, 4, 2, 3]
    assert C.leaves_list(Z, count_sort='descending') == [3, 2, 4, 1, 0]
    assert C.leaves_list(Z, distance_sort='ascending') == [4, 2, 3, 0, 1]
    assert C.leaves_list(Z, distance_sort='descending') == [1, 0, 3, 2, 4]


def test_cut_tree_and_fcluster(blocks):
    X, groups = blocks
    Z = C.linkage(X, 'average')
    labels = C.cut_tree(Z, 3)
    assert set(labels) == {1, 2, 3}
    for g in np.unique(groups):
        assert len(set(labels[groups == g])) == 1
    # numbered by order of appearance along the leaves
    order = C.leaves_list(Z)
    seen = list(dict.fromkeys(labels[order]))
    assert seen == [1, 2, 3]
    assert set(C.cut_tree(Z, 1)) == {1}
    assert len(set(C.cut_tree(Z, 10))) == 10
    with pytest.raises(ValueError):
        C.cut_tree(Z, 0)
    d = C.fcluster(Z, 5.0, criterion='distance')
    assert len(set(d)) == 3
    with pytest.raises(ValueError):
        C.fcluster(Z, 2, criterion='bogus')


def test_dendrogram_coordinates_and_colors():
    X = np.array([[0.0], [1.0], [5.0], [6.0], [20.0]])
    Z = C.linkage(X, 'single')
    d = C.dendrogram(Z, positions=np.arange(5) + 0.5, color_threshold=3,
                     labels=list('abcde'))
    assert d['leaves'] == [4, 0, 1, 2, 3]
    assert d['ivl'] == ['e', 'a', 'b', 'c', 'd']
    assert len(d['icoord']) == len(d['dcoord']) == len(d['color_list']) == 4
    # the two low merges get distinct cluster colours, the rest are above
    assert d['color_list'].count('C0') == 2
    assert {'C1', 'C2'} <= set(d['color_list'])
    leaf_x = sorted({x for ic, dc in zip(d['icoord'], d['dcoord'])
                     for x, y in zip(ic, dc) if y == 0})
    np.testing.assert_allclose(leaf_x, np.arange(5) + 0.5)
    assert d['leaves_color_list'][0] == 'C0'
    plain = C.dendrogram(Z)
    assert set(plain['color_list']) == {'C0'}
    custom = C.dendrogram(Z, link_color_func=lambda k: 'red')
    assert set(custom['color_list']) == {'red'}
    with pytest.raises(ValueError):
        C.dendrogram(Z, positions=[1, 2])
    with pytest.raises(ValueError):
        C.dendrogram(Z, color_threshold='bad')


# --------------------------------------------------------------------------
# Parity with scipy (optional, only when scipy is installed)
# --------------------------------------------------------------------------
@pytest.fixture
def H():
    return pytest.importorskip('scipy.cluster.hierarchy')


@pytest.mark.parametrize('metric', C.METRICS)
def test_distances_match_scipy(metric, rng):
    pytest.importorskip('scipy')
    from scipy.spatial.distance import pdist, squareform
    X = rng.normal(size=(30, 6))
    if metric == 'jaccard':
        X = (X > 0).astype(float)
    kw = {'p': 3} if metric == 'minkowski' else {}
    name = 'cityblock' if metric == 'manhattan' else metric
    np.testing.assert_allclose(C.pairwise_distances(X, metric, **kw),
                               squareform(pdist(X, name, **kw)), atol=1e-10)


@pytest.mark.parametrize('method', C.METHODS)
def test_linkage_matches_scipy(method, H):
    X = np.random.RandomState(7).normal(size=(80, 5))
    Zs = H.linkage(X, method)
    Zm = C.linkage(X, method)
    np.testing.assert_allclose(Zm, Zs, rtol=1e-9, atol=1e-12)
    assert C.leaves_list(Zm) == H.leaves_list(Zs).tolist()


@pytest.mark.parametrize('count_sort', [False, 'ascending', 'descending'])
@pytest.mark.parametrize('distance_sort', [False, 'ascending', 'descending'])
def test_dendrogram_matches_scipy(count_sort, distance_sort, H):
    X = np.random.RandomState(11).normal(size=(40, 4))
    Z = H.linkage(X, 'average')
    t = 0.6 * Z[:, 2].max()
    ds = H.dendrogram(Z, no_plot=True, count_sort=count_sort,
                      distance_sort=distance_sort, color_threshold=t)
    dm = C.dendrogram(Z, count_sort=count_sort, distance_sort=distance_sort,
                      color_threshold=t)
    for key in ('leaves', 'color_list', 'leaves_color_list'):
        assert dm[key] == list(ds[key])
    np.testing.assert_allclose(dm['icoord'], ds['icoord'])
    np.testing.assert_allclose(dm['dcoord'], ds['dcoord'])


def test_optimal_ordering_not_worse_than_scipy(H):
    from scipy.spatial.distance import pdist
    X = np.random.RandomState(5).normal(size=(60, 4))
    D = C.pairwise_distances(X)
    Zs = H.optimal_leaf_ordering(H.linkage(X, 'average'), pdist(X))
    Zm = C.linkage(X, 'average', optimal_ordering=True)
    assert adjacent_cost(D, C.leaves_list(Zm)) <= \
        adjacent_cost(D, H.leaves_list(Zs)) + 1e-9


def test_fcluster_matches_scipy(H):
    X = np.random.RandomState(9).normal(size=(50, 3))
    Z = H.linkage(X, 'complete')
    for k in (2, 5, 9):
        assert H.is_isomorphic(C.fcluster(Z, k), H.fcluster(Z, k, 'maxclust'))
    t = 0.5 * (Z[20, 2] + Z[21, 2])
    assert H.is_isomorphic(C.fcluster(Z, t, 'distance'),
                           H.fcluster(Z, t, 'distance'))
