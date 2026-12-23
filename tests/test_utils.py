import numpy as np
import pytest
from matplotlib.colors import to_rgba

from nheatmap import _utils as U


def test_as_matrix_numpy_defaults():
    v, rl, cl, labeled = U.as_matrix([[1, 2, 3], [4, 5, 6]])
    assert v.dtype == float and v.shape == (2, 3)
    assert list(rl) == [0, 1] and list(cl) == [0, 1, 2]
    assert labeled == (False, False)


def test_as_matrix_labels_and_errors():
    v, rl, cl, labeled = U.as_matrix(np.ones((2, 2)), row_labels=['a', 'b'])
    assert labeled == (True, False) and list(rl) == ['a', 'b']
    with pytest.raises(ValueError):
        U.as_matrix(np.ones(3))
    with pytest.raises(ValueError):
        U.as_matrix(np.ones((0, 3)))
    with pytest.raises(ValueError):
        U.as_matrix(np.ones((2, 2)), row_labels=['a'])


def test_as_matrix_sparse_like():
    class FakeSparse:
        def toarray(self):
            return np.eye(3)
    v, *_ = U.as_matrix(FakeSparse())
    np.testing.assert_array_equal(v, np.eye(3))


def test_scale_rows_and_columns():
    X = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0], [0.0, 5.0, 10.0]])
    R = U.scale_values(X, 'row')
    np.testing.assert_allclose(R[0], [-1, 0, 1])
    np.testing.assert_allclose(R[1], 0)  # constant row stays finite
    C = U.scale_values(X, 'column')
    np.testing.assert_allclose(C.mean(axis=0), 0, atol=1e-12)
    assert U.scale_values(X, None) is X
    with pytest.raises(ValueError):
        U.scale_values(X, 'diagonal')


def test_track_numeric_and_categorical():
    t = U.Track('x', np.array([3, 1, 2], dtype=np.int16))
    assert t.numeric and t.values.dtype == float
    c = U.Track('c', np.array(['b', 'a', None, 'b'], dtype=object))
    assert not c.numeric
    assert c.categories == ['a', 'b']
    assert list(c.codes) == [1, 0, -1, 1]
    assert c.has_missing
    assert c.present_categories() == ['a', 'b']
    b = U.Track('b', np.array([True, False]).astype(object))
    assert b.categories == [False, True]


def test_natural_sort_of_categories():
    t = U.Track('k', np.array(['10', '2', '1'], dtype=object))
    assert t.categories == ['1', '2', '10']
    mixed = U.Track('m', np.array([1, 'a', 2], dtype=object))
    assert mixed.categories == [1, 2, 'a']


def test_track_take_keeps_codes():
    t = U.Track('c', np.array(['x', 'y', 'z'], dtype=object))
    s = t.take([2, 0])
    assert list(s.values) == ['z', 'x'] and list(s.codes) == [2, 0]
    assert list(t.codes) == [0, 1, 2]


def test_as_tracks_from_dict_and_array():
    labels = np.array(['r1', 'r2', 'r3'])
    tracks = U.as_tracks({'a': [1, 2, 3], 'b': ['x', 'y', 'x']}, labels,
                         True, 'row')
    assert list(tracks) == ['a', 'b']
    assert tracks['a'].numeric and not tracks['b'].numeric
    single = U.as_tracks(np.array([0.1, 0.2, 0.3]), labels, True, 'row')
    assert list(single) == ['annotation']
    with pytest.raises(ValueError):
        U.as_tracks({'a': [1, 2]}, labels, True, 'row')
    with pytest.raises(TypeError):
        U.as_tracks(np.ones((3, 2)), labels, True, 'row')
    assert U.as_tracks(None, labels, True, 'row') == {}


def test_resolve_order_positions_labels_masks():
    labels = np.array(['a', 'b', 'c'])
    np.testing.assert_array_equal(U.resolve_order([2, 0], labels, 'o'),
                                  [2, 0])
    np.testing.assert_array_equal(U.resolve_order(['c', 'a'], labels, 'o'),
                                  [2, 0])
    np.testing.assert_array_equal(
        U.resolve_order([True, False, True], labels, 'o'), [0, 2])
    np.testing.assert_array_equal(U.resolve_order([-1], labels, 'o'), [2])
    with pytest.raises(KeyError):
        U.resolve_order(['zz'], labels, 'o')
    with pytest.raises(IndexError):
        U.resolve_order([5], labels, 'o')
    # integer labels are matched as labels first
    int_labels = np.array([10, 20, 30])
    np.testing.assert_array_equal(U.resolve_order([30, 10], int_labels, 'o'),
                                  [2, 0])
    np.testing.assert_array_equal(U.resolve_order([1], int_labels, 'o'), [1])


def test_sort_order_missing_last():
    t = U.Track('v', np.array([3.0, np.nan, 1.0, 2.0]))
    assert list(U.sort_order(t, True)) == [2, 3, 0, 1]
    assert list(U.sort_order(t, False)) == [0, 3, 2, 1]
    c = U.Track('c', np.array(['b', None, 'a'], dtype=object))
    assert list(U.sort_order(c, True)) == [2, 0, 1]


def test_category_colors_variants():
    cats = ['a', 'b', 'c']
    d = U.category_colors(cats, {'a': 'red', 'b': 'green', 'c': 'blue',
                                 'unused': 'black'})
    assert d == [to_rgba('red'), to_rgba('green'), to_rgba('blue')]
    # integer categories matched against string keys
    assert U.category_colors([1], {'1': 'red'}) == [to_rgba('red')]
    with pytest.raises(ValueError, match='no entry'):
        U.category_colors(cats, {'a': 'red'})
    lst = U.category_colors(cats, ['red', 'blue'])
    assert lst[2] == to_rgba('red')
    named = U.category_colors(cats, 'viridis')
    assert len(named) == 3 and named[0] != named[2]
    assert len(U.category_colors(['only'], 'viridis')) == 1


def test_get_cmap_returns_copy():
    a = U.get_cmap('viridis')
    b = U.with_bad(a, 'red')
    nan = np.ma.masked_invalid([np.nan])
    assert tuple(b(nan)[0]) == to_rgba('red')
    assert tuple(U.get_cmap('viridis')(nan)[0]) != to_rgba('red')
    assert U.is_cmap_like('magma') and not U.is_cmap_like('red')


def test_text_extent_rotation():
    w, h = U.text_extent(['hello world'], 10)
    assert w > h > 0
    w90, h90 = U.text_extent(['hello world'], 10, rotation=90)
    assert w90 == pytest.approx(h, rel=1e-6)
    assert h90 == pytest.approx(w, rel=1e-6)
    assert U.text_extent([], 10) == (0.0, 0.0)
