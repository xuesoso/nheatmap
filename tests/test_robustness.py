"""Label alignment, rendering of tiny cells, option checks and clustering
options (groups, per-axis settings, precomputed trees)."""
import warnings

import matplotlib as mpl
import numpy as np
import pytest

from nheatmap import cluster as C
from nheatmap import nhm
from nheatmap import _utils as U

LABELS = np.array(list('abcdefgh'))


@pytest.fixture
def X(rng):
    return rng.rand(8, 5)


# ----------------------------------------------------------------- alignment
def align(meta, target=LABELS, labeled=True):
    return U._align_positions(np.asarray(meta), np.asarray(target), labeled,
                              len(target), 'row')


def test_alignment_by_label():
    assert align(list('abcdefgh')) is None
    assert list(align(list('hgfedcba'))) == list(range(7, -1, -1))
    # identical labels are aligned even when some are repeated
    assert align(list('aabb'), list('aabb')) is None
    # duplicates of unused labels do not matter
    assert list(align(list('zzba'), list('ab'))) == [3, 2]


def test_partial_match_is_an_error():
    with pytest.raises(ValueError, match="no entry for 1 of the 8.*'a'"):
        align(list('hgfedcbA'))


def test_ambiguous_match_is_an_error():
    with pytest.raises(ValueError, match='several entries'):
        align(list('baa'), list('ab'))


def test_unrelated_labels_warn_unless_default_index():
    with pytest.warns(UserWarning, match='aligning by position'):
        assert align(list('stuvwxyz')) is None
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert align(range(8)) is None
        assert align(list('stuvwxyz'), labeled=False) is None


def test_column_labels_do_not_label_the_rows(X):
    pd = pytest.importorskip('pandas')
    meta = pd.DataFrame({'k': np.arange(8.)}, index=range(7, -1, -1))
    g = nhm(X, col_labels=list('vwxyz'), dfr=meta)
    assert list(g.row_tracks['k'].values) == list(range(8))


def test_object_numbers_are_numeric():
    t = U.Track('k', np.array([1, None, 2.5], dtype=object))
    assert t.numeric and t.has_missing
    assert not U.Track('k', np.array([True, None], dtype=object)).numeric
    assert not U.Track('k', np.array(['1', None], dtype=object)).numeric
    # explicit categories win
    assert not U.Track('k', np.array([1, 2], dtype=object), [1, 2]).numeric


# ----------------------------------------------------------------- rendering
def heatmap_pixels(g):
    fig = g.fig
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    H, W = rgb.shape[:2]
    box = g.axes['center'].get_position()
    return rgb[int(H * (1 - box.y1)) + 4:int(H * (1 - box.y0)) - 4,
               int(W * box.x0) + 4:int(W * box.x1) - 4]


@pytest.mark.parametrize('row', [101, 1234, 2502, 4711])
def test_no_row_disappears_when_cells_are_subpixel(row):
    Y = np.zeros((5000, 4))
    Y[row] = 1
    g = nhm(Y, show_cbar=False)
    g.run()
    px = heatmap_pixels(g)
    assert np.abs(px - px[0]).sum(axis=2).max() > 6


def test_subpixel_averages_stay_on_the_colormap():
    Y = np.zeros((5000, 4))
    Y[::40] = 1
    g = nhm(Y, show_cbar=False)
    g.run()
    ramp = mpl.cm.get_cmap if not hasattr(mpl, 'colormaps') else \
        mpl.colormaps.__getitem__
    lut = ramp('viridis')(np.arange(256), bytes=True)[:, :3].astype(int)
    px = heatmap_pixels(g)[:, 50]
    off = np.abs(px[:, None] - lut[None]).max(axis=2).min(axis=1)
    assert len(np.unique(px, axis=0)) > 2 and off.max() <= 2


def test_subpixel_rows_keep_sharp_columns():
    Y = np.tile([0.0, 1.0, 0.0, 1.0], (5000, 1))
    g = nhm(Y, show_cbar=False)
    g.run()
    line = heatmap_pixels(g)[50]
    mixed = [not (np.abs(p - line[10]).sum() < 6
                  or np.abs(p - line[150]).sum() < 6) for p in line]
    assert sum(mixed) <= 3 * 4  # a few pixels per column edge


def test_subpixel_categories_never_show_a_third_category():
    # averaging the codes of 'a' and 'c' would give 'b'
    cats = np.tile(['a', 'c'], 2500)
    cats[0] = 'b'
    g = nhm(np.zeros((5000, 3)), dfr={'k': cats}, show_cbar=False,
            cmaps={'k': {'a': '#ff0000', 'b': '#00ff00', 'c': '#0000ff'}})
    g.run()
    fig = g.fig
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    H, W = rgb.shape[:2]
    box = g.axes['left']['k'].get_position()
    col = rgb[int(H * (1 - box.y1)) + 10:int(H * (1 - box.y0)) - 10,
              int(W * (box.x0 + box.x1) / 2)]
    assert col[:, 1].max() < 30
    assert col[:, 0].min() > 60 and col[:, 2].min() > 60


def test_interpolation_can_be_chosen(X):
    g = nhm(np.zeros((5000, 4)))
    g.run(center_args={'interpolation': 'nearest'})
    assert g.axes['center'].images[0].get_interpolation() == 'nearest'
    g = nhm(X, linewidths=1)  # ignored when cells are drawn with borders
    g.run(center_args={'interpolation': 'nearest'})


# ------------------------------------------------------------------- options
def test_saved_size_ignores_rcparams(X, tmp_path):
    import matplotlib.image as mimage
    out = str(tmp_path / 'a.png')
    with mpl.rc_context({'savefig.bbox': 'tight'}):
        nhm(X, figsize=(6, 6), heatmap_size=2).run(save=out, dpi=50)
    assert mimage.imread(out).shape[:2] == (300, 300)


def test_unknown_option_keys_warn(X):
    dfr = {'score': np.arange(8.)}
    for kw in ({'track_size': {'scroe': 1}}, {'panel_size': {'scroe': 1}},
               {'track_kinds': {'scroe': 'bar'}},
               {'cmaps': {'scroe': 'magma'}}):
        with pytest.warns(UserWarning, match="did you mean 'score'"):
            nhm(X, dfr=dfr, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # shared cmaps dictionaries may have unrelated entries
        nhm(X, dfr=dfr, cmaps={'score': 'magma', 'score 2': 'magma',
                               'other': 'tab10'})


def test_zero_heatmap_is_rejected(X):
    for kw in ({'heatmap_size': 0}, {'cell_size': (0, 1)},
               {'heatmap_size': (None, 0)}):
        with pytest.raises(ValueError, match='positive'):
            nhm(X, **kw)


def test_run_arguments_do_not_persist(X):
    g = nhm(X)
    g.run(center_args={'vmin': -5})
    assert g.cbar_data['__center__']['norm'].vmin == -5
    g.run()
    assert g.cbar_data['__center__']['norm'].vmin == X.min()


# ---------------------------------------------------------------- clustering
def test_elementwise_metrics_are_tiled_consistently(rng, monkeypatch):
    A = rng.rand(37, 6)
    A[A < 0.3] = 0
    for metric in ('cityblock', 'canberra', 'jaccard', 'chebyshev'):
        ref = C.pairwise_distances(A, metric)
        monkeypatch.setattr(C, '_TILE_ELEMENTS', 100)
        np.testing.assert_allclose(C.pairwise_distances(A, metric), ref)
        monkeypatch.undo()


def test_linkage_does_not_modify_distances(rng):
    D = C.pairwise_distances(rng.rand(9, 3))
    ref = D.copy()
    C.linkage(None, distances=D)
    np.testing.assert_array_equal(D, ref)
    with pytest.raises(ValueError, match='symmetric'):
        C.linkage(None, distances=rng.rand(4, 4))


def test_large_clustering_warns_about_memory(rng, monkeypatch):
    monkeypatch.setattr(C, '_WARN_N', 5)
    with pytest.warns(UserWarning, match='memory'):
        C.linkage(rng.rand(6, 2))


def test_per_axis_method_and_metric(X):
    g = nhm(X).hcluster(method='average', row_method='ward',
                        col_metric='correlation')
    np.testing.assert_allclose(g.rlinkage, C.linkage(X, 'ward'))
    np.testing.assert_allclose(g.clinkage,
                               C.linkage(X.T, 'average', 'correlation'))


def test_precomputed_linkage(X):
    Z = C.linkage(X, 'complete', 'cityblock')
    Y = X.copy()
    Y[0, 0] = np.nan  # the rows are not clustered again
    g = nhm(Y).hcluster(row_linkage=Z, col_cluster=False, cut_rows=2)
    g.run()
    assert list(g.rorder) == C.leaves_list(Z)
    assert g.rdendrogram['leaves'] == list(g.rorder)
    assert set(g.row_clusters) == {1, 2}
    with pytest.raises(ValueError, match='describes 7'):
        nhm(X).hcluster(row_linkage=Z[:6])
    bad = Z.copy()
    bad[0, 0] = bad[0, 1]
    with pytest.raises(ValueError, match='valid'):
        nhm(X).hcluster(row_linkage=bad)


def test_cluster_within_groups(X):
    groups = np.array(['b', 'a', 'b', None, 'a', 'b', 'c', 'a'], dtype=object)
    g = nhm(X, dfr={'g': groups}).hcluster(row_groups='g', method='ward')
    assert [groups[i] for i in g.rorder] == \
        ['a'] * 3 + ['b'] * 3 + ['c', None]
    assert list(g.row_clusters[g.rorder]) == [1, 1, 1, 2, 2, 2, 3, 4]
    pos, Z = g.row_group_linkages['a']
    assert list(pos) == [1, 4, 7]
    np.testing.assert_allclose(Z, C.linkage(X[pos], 'ward'))
    g.run(rdendrogram_args={'color_threshold': 'default'})
    assert g._row_layout.gaps == [3, 6, 7]
    d = g.rdendrogram
    assert d['leaves'] == list(g.rorder)
    assert d['ivl'] == [g.row_labels[i] for i in g.rorder]
    assert len(d['icoord']) == 4  # two merges in each group of three
    # every tree stays next to its own group
    centers = g._row_layout.centers
    for ic in d['icoord']:
        inside = (centers >= min(ic)) & (centers <= max(ic))
        assert len({groups[g.rorder[i]] for i in np.flatnonzero(inside)}) == 1
    # an ordinary clustering afterwards removes the groups
    g.hcluster()
    g.run()
    assert g.row_group_linkages is None and g._row_layout.gaps == []


def test_groups_given_as_arrays_and_singletons(X):
    g = nhm(X).hcluster(row_groups=np.repeat([2.0, 1.0], 4),
                        col_groups=list('vwxyz'))
    assert sorted(g.rorder[:4]) == [4, 5, 6, 7]
    g.run()  # every column is its own group: nothing to draw in the tree
    assert g.cdendrogram['icoord'] == []


def test_group_errors(X):
    g = nhm(X, dfr={'g': list('aabbccdd')})
    with pytest.raises(KeyError):
        g.hcluster(row_groups='nope')
    with pytest.raises(ValueError, match='combined'):
        g.hcluster(row_groups='g', cut_rows=2)
    with pytest.raises(ValueError, match='row_cluster'):
        g.hcluster(row_groups='g', row_cluster=False)
    g.hcluster(row_groups='g')
    with pytest.raises(RuntimeError, match='without groups'):
        g.cut(rows=2)


def test_anndata_obs_key_as_group(rng):
    ad = pytest.importorskip('anndata')
    pd = pytest.importorskip('pandas')
    obs = pd.DataFrame({'type': pd.Categorical(['y', 'x'] * 5,
                                               categories=['y', 'x'])},
                       index=['c%d' % i for i in range(10)])
    a = ad.AnnData(X=rng.rand(10, 4), obs=obs)
    g = nhm.from_anndata(a, groupby='type').hcluster(row_groups='type')
    assert list(g.row_group_linkages) == ['y', 'x']
    assert sorted(g.rorder[:5]) == [0, 2, 4, 6, 8]
    g.run()
    assert g._row_layout.gaps == [5]
    # keys that are not displayed can be used too
    nhm(a).hcluster(row_groups='type').run()
