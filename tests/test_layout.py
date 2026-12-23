"""Element sizes are explicit (inches) and predictable."""
import warnings

import numpy as np
import pytest

from nheatmap import nhm


def size_in(g, ax):
    W, H = g.fig.get_size_inches()
    pos = ax.get_position()
    return pos.width * W, pos.height * H


def rect_in(g, ax):
    W, H = g.fig.get_size_inches()
    pos = ax.get_position()
    return pos.x0 * W, pos.y0 * H, pos.width * W, pos.height * H


def make(n_rows=10, n_cols=6, **kwargs):
    rng = np.random.RandomState(0)
    X = rng.rand(n_rows, n_cols)
    return nhm(X, row_labels=['r{}'.format(i) for i in range(n_rows)],
               col_labels=['c{}'.format(i) for i in range(n_cols)], **kwargs)


def annotated(**kwargs):
    rng = np.random.RandomState(1)
    return make(dfr={'grp': np.repeat(['a', 'b'], 5),
                     'val': rng.rand(10)},
                dfc={'top': np.arange(6.0)}, **kwargs)


def test_default_is_sized_to_contents():
    g = annotated()
    g.hcluster()
    fig, _ = g.run()
    assert size_in(g, g.axes['center']) == pytest.approx((4, 4))
    assert size_in(g, g.axes['left']['grp']) == pytest.approx((0.2, 4))
    assert size_in(g, g.axes['top']['top']) == pytest.approx((4, 0.2))
    assert size_in(g, g.axes['row_dendrogram'])[0] == pytest.approx(0.8)
    assert size_in(g, g.axes['col_dendrogram'])[1] == pytest.approx(0.8)
    assert size_in(g, g.caxs['__center__']) == pytest.approx((0.15, 1.0))
    assert tuple(fig.get_size_inches()) == pytest.approx(g.layout['figsize'])
    assert g.layout['scale'] == 1


def test_explicit_sizes_are_exact():
    g = annotated(heatmap_size=(3, 2), track_size={'grp': 0.35},
                  panel_size=0.5, dendrogram_size=(0.4, 0.6),
                  colorbar_size=(0.1, 0.7), track_kinds={'val': 'bar'})
    g.hcluster()
    g.run()
    assert size_in(g, g.axes['center']) == pytest.approx((3, 2))
    assert size_in(g, g.axes['left']['grp'])[0] == pytest.approx(0.35)
    assert size_in(g, g.axes['left']['val'])[0] == pytest.approx(0.5)
    assert size_in(g, g.axes['top']['top'])[1] == pytest.approx(0.2)
    assert size_in(g, g.axes['row_dendrogram'])[0] == pytest.approx(0.4)
    assert size_in(g, g.axes['col_dendrogram'])[1] == pytest.approx(0.6)
    assert size_in(g, g.caxs['__center__']) == pytest.approx((0.1, 0.7))


def test_dendrogram_multipliers():
    g = make(dendrogram_size=0.5, rdendrogram_size=2, cdendrogram_size=0.5)
    g.hcluster()
    g.run()
    assert size_in(g, g.axes['row_dendrogram'])[0] == pytest.approx(1.0)
    assert size_in(g, g.axes['col_dendrogram'])[1] == pytest.approx(0.25)


def test_spacing_between_panels():
    g = annotated(spacing=(0.1, 0.2))
    g.run()
    x_grp, _, w_grp, _ = rect_in(g, g.axes['left']['grp'])
    x_c, y_c, _, h_c = rect_in(g, g.axes['center'])
    assert x_c - (x_grp + w_grp) == pytest.approx(0.1)
    _, y_top, _, _ = rect_in(g, g.axes['top']['top'])
    assert y_top - (y_c + h_c) == pytest.approx(0.2)


def test_adding_elements_does_not_resize_others():
    base = make(heatmap_size=(3, 3), dfr={'a': np.arange(10.0)})
    base.run()
    ref_center = size_in(base, base.axes['center'])
    ref_track = size_in(base, base.axes['left']['a'])
    long_labels = ['a very long row label {}'.format(i) for i in range(10)]
    more = nhm(np.random.rand(10, 6), row_labels=long_labels,
               heatmap_size=(3, 3),
               dfr={'a': np.arange(10.0), 'b': np.repeat(list('xy'), 5),
                    'c': np.arange(10) % 3},
               dfc={'t': np.repeat(['p', 'q', 'r'], 2)})
    more.hcluster()
    more.run()
    assert size_in(more, more.axes['center']) == pytest.approx(ref_center)
    assert size_in(more, more.axes['left']['a']) == pytest.approx(ref_track)
    # the figure grew instead
    assert more.layout['figsize'][0] > base.layout['figsize'][0]


def test_figsize_only_resizes_the_heatmap():
    sizes = []
    for figsize in [(7, 7), (9, 6)]:
        g = annotated(figsize=figsize)
        g.hcluster()
        fig, _ = g.run()
        assert tuple(fig.get_size_inches()) == pytest.approx(figsize)
        sizes.append({
            'center': size_in(g, g.axes['center']),
            'grp': size_in(g, g.axes['left']['grp'])[0],
            'top': size_in(g, g.axes['top']['top'])[1],
            'rdend': size_in(g, g.axes['row_dendrogram'])[0],
            'cdend': size_in(g, g.axes['col_dendrogram'])[1],
            'cbar': size_in(g, g.caxs['__center__'])})
    a, b = sizes
    for key in ('grp', 'top', 'rdend', 'cdend', 'cbar'):
        assert a[key] == pytest.approx(b[key])
    # the heatmap absorbs the difference exactly
    assert b['center'][0] - a['center'][0] == pytest.approx(2)
    assert b['center'][1] - a['center'][1] == pytest.approx(-1)


def test_cell_size_with_gaps():
    g = make(cell_size=(0.3, 0.2), gaps_row=[4], gaps_col=[2, 4],
             gap_size=0.1)
    g.run()
    assert size_in(g, g.axes['center']) == pytest.approx(
        (6 * 0.3 + 2 * 0.1, 10 * 0.2 + 0.1))
    assert g.layout['cell_size'] == pytest.approx((0.3, 0.2))


def test_cell_size_with_figsize_keeps_cells():
    g = make(cell_size=0.25, figsize=(6, 6))
    fig, _ = g.run()
    assert tuple(fig.get_size_inches()) == pytest.approx((6, 6))
    assert g.layout['cell_size'] == pytest.approx((0.25, 0.25))
    # contents are centered in the figure
    x, y, w, h = rect_in(g, g.axes['center'])
    assert 0 < x and x + w < 6 and 0 < y and y + h < 6


def test_partial_heatmap_size_fills_the_other_dimension():
    g = make(figsize=(6, 5), heatmap_size=(2, None))
    fig, _ = g.run()
    w, h = size_in(g, g.axes['center'])
    assert w == pytest.approx(2)
    assert tuple(fig.get_size_inches()) == pytest.approx((6, 5))
    # the free height fills the figure: the margins are all that is left
    _, y, _, _ = rect_in(g, g.axes['center'])
    assert y + h == pytest.approx(5 - g.margin)


def test_fixed_heatmap_too_big_for_figsize_enlarges_and_warns():
    g = make(heatmap_size=5, figsize=(4, 4))
    with pytest.warns(UserWarning, match='enlarged'):
        fig, _ = g.run()
    assert size_in(g, g.axes['center']) == pytest.approx((5, 5))
    W, H = fig.get_size_inches()
    assert W > 5 and H > 5


def test_fit_scale():
    natural = annotated()
    natural.hcluster()
    natural.run()
    g = annotated(figsize=(4, 4), fit='scale')
    g.hcluster()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig, _ = g.run()
    W, H = fig.get_size_inches()
    assert (W, H) == pytest.approx((4, 4))
    s = g.layout['scale']
    assert 0 < s < 1
    nW, nH = natural.layout['figsize']
    assert max(nW * s / W, nH * s / H) == pytest.approx(1, abs=0.01)
    # proportions are kept
    for get in (lambda x: size_in(x, x.axes['center']),
                lambda x: size_in(x, x.axes['left']['grp']),
                lambda x: size_in(x, x.axes['row_dendrogram'])):
        assert np.asarray(get(g)) == pytest.approx(
            np.asarray(get(natural)) * s)
    assert g.axes['center'].get_yticklabels()[0].get_fontsize() == \
        pytest.approx(natural.axes['center'].get_yticklabels()[0]
                      .get_fontsize() * s)


@pytest.mark.parametrize('kwargs', [
    {}, {'figsize': (5, 5)}, {'cell_size': 0.3}, {'xrot': 90},
    {'figsize': (8, 3), 'fit': 'scale'}, {'show_cbar': False},
])
def test_contents_stay_inside_the_figure(kwargs):
    g = annotated(**kwargs)
    g.hcluster()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, _ = g.run()
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W, H = fig.get_size_inches()
    tol = 0.02
    assert bb.x0 > -tol and bb.y0 > -tol
    assert bb.x1 < W + tol and bb.y1 < H + tol


def test_saved_file_has_the_reported_size(tmp_path):
    import matplotlib.image as mimage
    g = annotated(cell_size=0.25)
    g.run(save=str(tmp_path / 'out.png'), dpi=50)
    W, H = g.layout['figsize']
    img = mimage.imread(str(tmp_path / 'out.png'))
    # matplotlib truncates or rounds to whole pixels depending on version
    assert abs(img.shape[0] - H * 50) <= 1
    assert abs(img.shape[1] - W * 50) <= 1


def test_layout_report():
    g = annotated()
    text = g.describe_layout()
    W, H = g.layout['figsize']
    assert 'figure: {:.3f} x {:.3f} in'.format(W, H) in text
    assert 'heatmap' in text and 'left: grp' in text
    assert 'colorbar: heatmap' in text and 'legend: grp' in text
    # same as what run() draws
    g.run()
    assert size_in(g, g.axes['left']['grp']) == pytest.approx(
        g.layout['left']['grp'][2:])
    assert tuple(g.fig.get_size_inches()) == pytest.approx((W, H))


def test_size_validation():
    with pytest.raises(ValueError):
        make(heatmap_size=3, cell_size=0.1)
    with pytest.raises(ValueError):
        make(fit='scale')
    with pytest.raises(ValueError):
        make(figsize=(4, 4), fit='stretch')
    with pytest.raises(ValueError):
        make(track_size=-1)
    with pytest.raises(TypeError):
        make(heatmap_size='big')
    with pytest.raises(ValueError):
        make(colorbar_size=(0, 1))


def test_wspace_hspace_are_deprecated():
    with pytest.warns(DeprecationWarning):
        g = make(wspace=0.5)
    assert g.spacing[0] == pytest.approx(0.3)
    with pytest.warns(DeprecationWarning):
        g = make(hspace=0.5)
    assert g.spacing[1] == pytest.approx(0.3)


@pytest.mark.parametrize('srot', [None, 90, -90, 0])
def test_track_titles_are_centered_on_their_track(srot):
    """Measured on the drawn pixels, not on the text's bounding box."""
    X = np.random.RandomState(0).rand(10, 6)
    g = nhm(X, dfr={'cell kind': list('ab') * 5},
            dfc={'tidal bed': list('ab') * 3}, srot=srot, showxticks=False,
            showyticks=False)
    g.run()
    fig, dpi = g.fig, 200
    fig.set_dpi(dpi)
    titles = [(g.axes['left']['cell kind'], 0),
              (g.axes['top']['tidal bed'], 1)]
    texts = [(ax, axis, ax.texts[0]) for ax, axis in titles]
    for artist in fig.get_children():
        artist.set_visible(artist is fig.patch)
    for ax, axis, text in texts:
        ax.set_visible(True)
        for child in ax.get_children():
            child.set_visible(child is text)
        fig.canvas.draw()
        ink = np.asarray(fig.canvas.buffer_rgba())[..., 0] < 128
        rows, cols = np.nonzero(ink)
        box = ax.get_window_extent()
        if axis == 0:
            drawn = (cols.min() + cols.max() + 1) / 2
            center = (box.x0 + box.x1) / 2
            # the title stays above the track
            assert ink.shape[0] - rows.max() - 1 >= box.y1 - 1
        else:
            drawn = ink.shape[0] - (rows.min() + rows.max() + 1) / 2
            center = (box.y0 + box.y1) / 2
        assert abs(drawn - center) / dpi < 0.012  # inches
        ax.set_visible(False)
