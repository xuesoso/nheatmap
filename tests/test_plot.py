import warnings

import matplotlib
import numpy as np
import pytest
from matplotlib.collections import LineCollection, QuadMesh
from matplotlib.colors import to_rgba
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle

from nheatmap import MathTextSciFormatter, MidpointNormalize, nhm


def labels(n, prefix):
    return ['{}{}'.format(prefix, i) for i in range(n)]


def tick_texts(ticklabels):
    return [t.get_text() for t in ticklabels]


@pytest.fixture
def g_small(blocks):
    X, groups = blocks
    return nhm(X, row_labels=labels(10, 'r'), col_labels=labels(6, 'c'),
               dfr={'group': groups.astype(int).astype(str),
                    'score': np.linspace(0, 1, 10)},
               dfc={'half': np.repeat(['L', 'R'], 3)},
               figsize=(6, 6))


def test_basic_run_returns_figure_and_grid(g_small):
    fig, plots = g_small.run()
    assert isinstance(fig, matplotlib.figure.Figure)
    ci, cj = g_small.center_plot
    assert plots[ci][cj] is g_small.axes['center']
    # left plots in the center row, top plots in the center column
    assert plots[ci][0] is g_small.axes['left']['score']
    assert plots[0][cj] is g_small.axes['top']['half']
    assert plots[0][0] is None


def test_rows_are_drawn_top_down(g_small):
    g_small.rorder = np.array([3, 1, 2, 0, 4, 5, 6, 7, 8, 9])
    g_small.run()
    ax = g_small.axes['center']
    lo, hi = ax.get_ylim()
    assert lo > hi  # y axis inverted: first displayed row at the top
    assert tick_texts(ax.get_yticklabels()) == \
        ['r{}'.format(i) for i in g_small.rorder]
    img = ax.images[0] if ax.images else None
    if img is not None:
        np.testing.assert_allclose(img.get_array()[0],
                                   g_small._values[3][g_small.corder])


def test_hcluster_groups_rows_and_aligns_dendrogram(blocks):
    X, groups = blocks
    g = nhm(X, figsize=(5, 5))
    g.hcluster()
    displayed = groups[g.rorder]
    # each group is contiguous after clustering
    changes = np.count_nonzero(displayed[1:] != displayed[:-1])
    assert changes == 2
    g.run()
    d = g.rdendrogram
    assert d['leaves'] == list(g.rorder)
    leaf_y = sorted({y for ic, dc in zip(d['icoord'], d['dcoord'])
                     for y, h in zip(ic, dc) if h == 0})
    np.testing.assert_allclose(leaf_y, g._row_layout.centers)
    dax = g.axes['row_dendrogram']
    assert any(isinstance(c, LineCollection) for c in dax.collections)
    lo, hi = dax.get_ylim()
    assert lo > hi  # same orientation as the heatmap
    assert dax.get_xlim()[0] > dax.get_xlim()[1]  # root on the left
    assert g.cdendrogram['leaves'] == list(g.corder)


def test_hcluster_options(blocks):
    X, _ = blocks
    g = nhm(X)
    assert g.hcluster(row_cluster=False, method='ward',
                      optimal_ordering=True) is g
    np.testing.assert_array_equal(g.rorder, np.arange(10))
    assert not g.showRdendrogram and g.showCdendrogram
    g.hcluster(showRdendrogram=False)
    assert g.rlinkage is not None and not g.showRdendrogram
    with pytest.raises(TypeError):
        g.hcluster(bogus=True)
    g.hcluster(metric='correlation', count_sort='ascending')
    g.run()


def test_single_row_cannot_cluster():
    g = nhm(np.arange(5.0)[None, :])
    with pytest.warns(UserWarning, match='single row'):
        g.hcluster()
    g.run()


def test_cut_rows_and_columns(blocks):
    X, groups = blocks
    g = nhm(X, figsize=(5, 5))
    g.hcluster(cut_rows=3, cut_cols=2)
    assert set(g.row_clusters) == {1, 2, 3}
    for grp in np.unique(groups):
        assert len(set(g.row_clusters[groups == grp])) == 1
    g.run()
    assert len(g._row_layout.gaps) == 2
    assert len(g._col_layout.gaps) == 1
    # the heatmap is drawn as one block per (row group, column group)
    assert len(g.axes['center'].images) + \
        len(g.axes['center'].collections) == 6
    g.cut(rows=False)
    g.run()
    assert g._row_layout.gaps == [] and g.row_clusters is None


def test_cut_requires_clustering(blocks):
    X, _ = blocks
    with pytest.raises(RuntimeError, match='hcluster'):
        nhm(X).cut(rows=2)


def test_cut_by_annotation_key(blocks):
    X, groups = blocks
    g = nhm(X, dfr={'group': groups.astype(int)}, rorder='group')
    g.cut(rows='group')
    g.run()
    assert len(g._row_layout.gaps) == 2
    with pytest.raises(KeyError):
        g.cut(rows='missing')


def test_manual_gaps(blocks):
    X, _ = blocks
    g = nhm(X, gaps_row=[2, 5], gaps_col=[3])
    g.run()
    assert g._row_layout.gaps == [2, 5] and g._col_layout.gaps == [3]
    assert g._row_layout.starts[2] > 2


def test_categorical_legend_uses_dict_colors(blocks):
    X, _ = blocks
    cats = np.array(['b', 'a'] * 5)
    g = nhm(X, dfr={'kind': cats},
            cmaps={'kind': {'a': 'red', 'b': 'blue', 'zzz': 'green'}})
    g.run()
    stored = g.legend_data['kind']
    assert stored['labels'] == ['a', 'b']
    assert stored['colors'] == [to_rgba('red'), to_rgba('blue')]
    leg = g.legends['kind']
    assert [t.get_text() for t in leg.get_texts()] == ['a', 'b']
    # the strip shows the right colours (row 0 is 'b' -> blue)
    ax = g.axes['left']['kind']
    art = (ax.images or ax.collections)[0]
    rgba = art.cmap(art.norm(art.get_array()))
    assert tuple(np.ravel(rgba)[:4]) == to_rgba('blue')


def test_missing_categories_get_na_entry(blocks):
    X, _ = blocks
    vals = np.array(['x', None] * 5, dtype=object)
    g = nhm(X, dfr={'k': vals}, na_color='#123456')
    g.run()
    assert g.legend_data['k']['labels'] == ['x', 'NA']
    assert g.legend_data['k']['colors'][-1] == to_rgba('#123456')


def test_numeric_tracks_of_any_dtype_get_colorbars(blocks):
    X, _ = blocks
    g = nhm(X, dfr={'i16': np.arange(10, dtype=np.int16),
                    'u8': np.arange(10, dtype=np.uint8),
                    'f32': np.linspace(0, 1, 10).astype(np.float32)})
    g.run()
    assert {'i16', 'u8', 'f32', '__center__'} <= set(g.cbar_data)
    assert {'i16', 'u8', 'f32', '__center__'} <= set(g.caxs)
    assert not g.legend_data


def test_nan_values_are_masked(blocks):
    X, _ = blocks
    X = X.copy()
    X[0, 0] = np.nan
    g = nhm(X, linewidths=0)
    g.run()
    arr = g.axes['center'].images[0].get_array()
    assert np.ma.is_masked(arr) and arr.mask[0, 0]


def test_linewidths_select_renderer(blocks):
    X, _ = blocks
    g = nhm(X, linewidths=0)
    g.run()
    assert isinstance(g.axes['center'].images[0], AxesImage)
    g = nhm(X, linewidths=0.5, figsize=(6, 6))
    g.run()
    assert isinstance(g.axes['center'].collections[0], QuadMesh)
    # automatic: borders are dropped when cells are tiny
    g = nhm(np.random.rand(90, 90), figsize=(3, 3))
    g.run()
    assert g._linewidths == 0 and g.axes['center'].images


def test_large_matrix_hides_ticks_and_uses_image():
    g = nhm(np.random.rand(500, 150))
    g.hcluster()
    g.run()
    assert not g.showxticks and not g.showyticks
    assert g.axes['center'].images


def test_center_args(blocks):
    X, _ = blocks
    g = nhm(X)
    g.run(center_args={'min': 0, 'max': 40, 'mid': 5, 'cbar_title': 'expr',
                       'rasterized': True})
    norm = g.cbar_data['__center__']['norm']
    assert isinstance(norm, MidpointNormalize)
    assert (norm.vmin, norm.vmax, norm.vcenter) == (0, 40, 5)
    texts = [t.get_text() for t in g.caxs['__center__'].texts]
    assert 'expr' in texts
    with pytest.warns(UserWarning, match='outside'):
        nhm(X).run(center_args={'mid': 1000})


def test_scale_rows(blocks):
    X, _ = blocks
    g = nhm(X, scale='row')
    np.testing.assert_allclose(g._values.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_array_equal(g._raw_values, X)


def test_rorder_by_key_descending(blocks):
    X, _ = blocks
    score = np.arange(10.0)
    g = nhm(X, dfr={'score': score}, rorder='score', rorder_ascending=False)
    np.testing.assert_array_equal(g.rorder, np.arange(10)[::-1])
    g.run()
    with pytest.raises(KeyError):
        nhm(X, dfr={'score': score}, rorder='nope')


def test_rorder_subset_and_labels(blocks):
    X, _ = blocks
    g = nhm(X, row_labels=labels(10, 'r'), rorder=['r4', 'r2'])
    np.testing.assert_array_equal(g.rorder, [4, 2])
    g.run()
    assert tick_texts(g.axes['center'].get_yticklabels()) == ['r4', 'r2']


def test_bottom_and_right_panels(blocks):
    X, _ = blocks
    g = nhm(X, row_labels=labels(10, 'r'), col_labels=labels(6, 'c'),
            dfr={'a': np.arange(10.0), 'b': np.arange(10.0)},
            dfc={'m': np.arange(6.0), 't': np.arange(6.0),
                 'cat': list('xxyyzz')},
            rrows=['b'], bcolumns=['m', 'cat'],
            track_kinds={'b': 'bar', 'm': 'line'}, figsize=(7, 7))
    assert g.lrows == ['a'] and g.tcolumns == ['t']
    g.run()
    axes = g.axes
    assert set(axes['right']) == {'b'} and set(axes['bottom']) == {'m', 'cat'}
    assert len(axes['right']['b'].patches) == 10  # bars
    assert axes['bottom']['m'].lines
    # tick labels move to the outermost panels
    assert tick_texts(axes['bottom']['cat'].get_xticklabels()) == \
        labels(6, 'c')
    assert tick_texts(axes['right']['b'].get_yticklabels()) == \
        labels(10, 'r')
    # bottom panels sit below the heatmap, right panels to its right
    c = axes['center'].get_position()
    assert axes['bottom']['m'].get_position().y1 <= c.y0 + 1e-9
    assert axes['right']['b'].get_position().x0 >= c.x1 - 1e-9
    assert 'b' not in g.cbar_data and 'm' not in g.cbar_data
    assert 'cat' in g.legend_data
    ci, cj = g.center_plot
    assert g.plots[ci][cj + 1] is axes['right']['b']
    assert g.plots[ci + 2][cj] is axes['bottom']['cat']


def test_scatter_panel_with_cmap(blocks):
    X, _ = blocks
    g = nhm(X, dfc={'s': np.arange(6.0)}, track_kinds={'s': 'scatter'},
            cmaps={'s': 'magma'})
    g.run()
    assert g.axes['top']['s'].collections


def test_invalid_track_kind(blocks):
    X, _ = blocks
    with pytest.raises(ValueError):
        nhm(X, track_kinds={'a': 'pie'})
    g = nhm(X, dfr={'c': list('ab') * 5}, track_kinds={'c': 'bar'})
    with pytest.raises(ValueError, match='categorical'):
        g.run()


def test_highlight_rows_and_columns(blocks):
    X, _ = blocks
    g = nhm(X, row_labels=labels(10, 'r'), col_labels=labels(6, 'c'))
    g.run(highlight_rows=['r1', 'r2', 'r7'], hix=['c0'],
          hiy_args={'edgecolor': 'blue'})
    rects = [p for p in g.axes['center'].patches if isinstance(p, Rectangle)]
    # r1-r2 are adjacent -> one box, r7 another, plus one column box
    assert len(rects) == 3
    colors = {t.get_text(): t.get_color()
              for t in g.axes['center'].get_yticklabels()}
    assert colors['r1'] == 'blue' and colors['r0'] != 'blue'
    with pytest.raises(KeyError):
        g.run(highlight_rows=['nope'])


def test_show_cbar_false_and_no_ticks(blocks):
    X, _ = blocks
    g = nhm(X, show_cbar=False, showxticks=False, showyticks=False)
    g.run()
    assert not g.caxs and not g.legends
    assert g.axes['center'].get_xticklabels() == [] or \
        tick_texts(g.axes['center'].get_xticklabels()) == []


def test_dendrogram_args(blocks):
    X, _ = blocks
    g = nhm(X)
    g.hcluster()
    g.run(rdendrogram_args={'color_threshold': 5, 'linewidth': 2})
    assert len(set(g.rdendrogram['color_list'])) > 1
    with pytest.warns(UserWarning, match='unsupported'):
        g.run(cdendrogram_args={'orientation': 'left'})


def test_save(tmp_path, blocks):
    X, _ = blocks
    out = tmp_path / 'fig.png'
    nhm(X).run(save=str(out), dpi=50)
    assert out.exists() and out.stat().st_size > 0
    out2 = tmp_path / 'fig.pdf'
    nhm(X).run(fn=str(out2))
    assert out2.exists()


def test_errors_on_bad_input(blocks):
    X, _ = blocks
    with pytest.raises(KeyError):
        nhm(X, dfr={'a': np.arange(10)}, lrows=['b'])
    with pytest.raises(ValueError):
        nhm(X, dfr={'a': np.arange(3)})
    with pytest.raises(ValueError):
        nhm(np.arange(4.0))


def test_deprecated_widths_warns(blocks):
    X, _ = blocks
    with pytest.warns(DeprecationWarning):
        nhm(X, widths=[1, 2])


def test_small_figure_warns(blocks):
    X, _ = blocks
    with pytest.warns(UserWarning, match='too small'):
        nhm(X, dfr={'a': np.arange(10.0)}, figsize=(1, 1)).run()


def test_dendrogram_sizes_not_swapped(blocks):
    X, _ = blocks
    g = nhm(X, rdendrogram_size=2, cdendrogram_size=0.5, figsize=(6, 6))
    g.hcluster()
    g.run()
    r = g.axes['row_dendrogram'].get_position()
    c = g.axes['col_dendrogram'].get_position()
    assert r.width * 6 > c.height * 6 * 2


def test_formatters():
    assert MathTextSciFormatter('%1.1e')(12345) == r'$1.2{\times}10^{4}$'
    assert MathTextSciFormatter('%1.1e')(0) == '$0.0$'
    norm = MidpointNormalize(vmin=0, vmax=10, vcenter=2)
    assert norm(2) == pytest.approx(0.5)
    assert norm(6) == pytest.approx(0.75)
    assert norm.inverse(0.75) == pytest.approx(6)
    masked = norm(np.ma.masked_invalid([np.nan, 1.0]))
    assert masked.mask[0] and not masked.mask[1]


def test_no_warnings_in_standard_use(blocks):
    X, groups = blocks
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = nhm(X, dfr={'g': groups.astype(str), 'v': np.arange(10.0)},
                dfc={'h': np.arange(6.0)}, figsize=(6, 6))
        g.hcluster(optimal_ordering=True, cut_rows=3)
        g.run(highlight_rows=[0])
