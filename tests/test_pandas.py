import numpy as np
import pytest

from nheatmap import nhm, scripts

pd = pytest.importorskip('pandas')


@pytest.fixture
def frames():
    np.random.seed(0)
    df = scripts.simulate_data(nrows=30, ncols=12)
    dfr = pd.DataFrame({'PC1': np.random.randn(30),
                        'cluster': np.random.choice(['1', '2', '10'], 30)},
                       index=df.index)
    dfc = pd.DataFrame({'score': np.random.randn(12),
                        'flag': np.random.rand(12) > 0.5}, index=df.columns)
    return df, dfr, dfc


def test_simulate_data_shapes_and_seed():
    a = scripts.simulate_data(nrows=31, ncols=20, random_state=1)
    b = scripts.simulate_data(nrows=31, ncols=20, random_state=1)
    assert a.shape == (31, 20)
    pd.testing.assert_frame_equal(a, b)
    v, rl, cl = scripts.simulate_data(nrows=9, ncols=6, as_frame=False,
                                      random_state=0)
    assert v.shape == (9, 6) and len(rl) == 9 and len(cl) == 6


def test_simulate_data_matches_legacy_global_seed():
    np.random.seed(0)
    a = scripts.simulate_data(nrows=30, ncols=12)
    np.random.seed(0)
    b = scripts.simulate_data(nrows=30, ncols=12)
    pd.testing.assert_frame_equal(a, b)


def test_dataframe_end_to_end(frames):
    df, dfr, dfc = frames
    g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(7, 7),
            cmaps={'cluster': 'Paired', 'PC1': 'RdYlGn'})
    g.hcluster()
    fig, plots = g.run()
    assert g.data is df
    assert list(g.data.index[g.rorder]) == \
        [t.get_text() for t in g.axes['center'].get_yticklabels()]
    # natural ordering of string cluster labels in the legend
    assert g.legend_data['cluster']['labels'] == ['1', '2', '10']
    assert g.legend_data['flag']['labels'] == ['False', 'True']


def test_metadata_aligned_by_label(frames):
    df, dfr, _ = frames
    shuffled = dfr.iloc[::-1]
    g1 = nhm(data=df, dfr=dfr)
    g2 = nhm(data=df, dfr=shuffled)
    np.testing.assert_array_equal(g1.row_tracks['PC1'].values,
                                  g2.row_tracks['PC1'].values)
    # a superset of the rows is fine too
    sub = df.iloc[5:10]
    g3 = nhm(data=sub, dfr=dfr)
    np.testing.assert_array_equal(g3.row_tracks['PC1'].values,
                                  dfr['PC1'].values[5:10])


def test_metadata_positional_when_labels_differ(frames):
    df, dfr, _ = frames
    g = nhm(data=df, dfr=dfr.reset_index(drop=True))
    np.testing.assert_array_equal(g.row_tracks['PC1'].values,
                                  dfr['PC1'].values)
    with pytest.raises(ValueError):
        nhm(data=df, dfr=dfr.reset_index(drop=True).iloc[:5])


def test_categorical_dtype_order_and_missing(frames):
    df, dfr, _ = frames
    cat = pd.Categorical(['b'] * 10 + ['a'] * 10 + [None] * 10,
                         categories=['b', 'a', 'unused'])
    g = nhm(data=df, dfr=pd.DataFrame({'c': cat}, index=df.index),
            rorder='c')
    assert g.row_tracks['c'].categories == ['b', 'a', 'unused']
    g.run()
    assert g.legend_data['c']['labels'] == ['b', 'a', 'NA']
    # sorting by a categorical follows the category order, missing last
    shown = g.row_tracks['c'].codes[g.rorder]
    assert list(shown[:10]) == [0] * 10 and list(shown[-10:]) == [-1] * 10


def test_nullable_and_bool_dtypes(frames):
    df, _, _ = frames
    meta = pd.DataFrame({'n': pd.array([1, None] * 15, dtype='Int64'),
                         'b': [True, False] * 15}, index=df.index)
    g = nhm(data=df, dfr=meta)
    assert g.row_tracks['n'].numeric and g.row_tracks['n'].has_missing
    assert not g.row_tracks['b'].numeric
    g.run()


def test_series_metadata(frames):
    df, dfr, _ = frames
    g = nhm(data=df, dfr=dfr['PC1'])
    assert list(g.row_tracks) == ['PC1']
    g.run()


def test_non_numeric_data_raises():
    df = pd.DataFrame({'a': ['x', 'y'], 'b': [1, 2]})
    with pytest.raises(TypeError, match='numeric'):
        nhm(df)


def test_same_key_in_rows_and_columns(frames):
    df, _, _ = frames
    g = nhm(df, dfr=pd.DataFrame({'k': np.arange(30.0)}, index=df.index),
            dfc=pd.DataFrame({'k': np.arange(12.0)}, index=df.columns))
    g.run()
    assert 'k' in g.cbar_data and 'k (top)' in g.cbar_data
