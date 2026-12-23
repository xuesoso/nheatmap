import numpy as np
import pytest

from nheatmap import nhm

ad = pytest.importorskip('anndata')
pd = pytest.importorskip('pandas')


@pytest.fixture
def adata():
    rng = np.random.RandomState(0)
    X = rng.rand(24, 8)
    obs = pd.DataFrame({
        'group': pd.Categorical(np.repeat(['T', 'B', 'NK'], 8)[
            rng.permutation(24)], categories=['T', 'B', 'NK']),
        'depth': rng.rand(24)}, index=['cell{}'.format(i) for i in range(24)])
    var = pd.DataFrame({'hv': np.arange(8) % 2 == 0},
                       index=['gene{}'.format(i) for i in range(8)])
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.layers['double'] = X * 2
    a.raw = a.copy()
    return a


def test_anndata_as_data(adata):
    g = nhm(adata, dfr=['group'], dfc='hv')
    assert g.size == (24, 8)
    assert list(g.row_labels) == list(adata.obs_names)
    assert list(g.row_tracks) == ['group'] and list(g.col_tracks) == ['hv']
    assert g.row_tracks['group'].categories == ['T', 'B', 'NK']
    g.hcluster()
    g.run()
    assert nhm(adata, dfr=True).row_tracks.keys() == {'group', 'depth'}
    with pytest.raises(KeyError):
        nhm(adata, dfr=['missing'])


def test_anndata_sparse_and_layer(adata):
    sp = pytest.importorskip('scipy.sparse')
    b = adata.copy()
    b.X = sp.csr_matrix(b.X)
    g = nhm(b)
    np.testing.assert_allclose(g._raw_values, adata.X)
    g = nhm(adata, layer='double')
    np.testing.assert_allclose(g._raw_values, adata.X * 2)


def test_from_anndata_groupby(adata):
    g = nhm.from_anndata(adata, var_names=['gene3', 'gene1'],
                         obs_keys='depth', var_keys=['hv'], groupby='group')
    assert list(g.col_labels) == ['gene3', 'gene1']
    np.testing.assert_allclose(g._raw_values, adata.X[:, [3, 1]])
    g.hcluster(row_cluster=False)
    g.run()
    assert len(g._row_layout.gaps) == 2
    codes = g.row_tracks['group'].codes[g.rorder]
    assert list(codes) == sorted(codes)
    assert g.adata is adata


def test_from_anndata_raw_and_errors(adata):
    g = nhm.from_anndata(adata, use_raw=True, var_names='gene0')
    assert g.size == (24, 1)
    with pytest.raises(KeyError):
        nhm.from_anndata(adata, var_names=['nope'])
    with pytest.raises(ValueError):
        nhm.from_anndata(adata, layer='double', use_raw=True)
    with pytest.raises(TypeError):
        nhm.from_anndata(np.ones((2, 2)))


def test_rorder_by_obs_key_not_in_dfr(adata):
    g = nhm(adata, rorder='depth')
    assert np.all(np.diff(adata.obs['depth'].values[g.rorder]) >= 0)


@pytest.mark.parametrize('sparse', [None, 'csr_matrix', 'csc_matrix'])
def test_backed_file(adata, tmp_path, sparse):
    """Files opened with ``backed='r'``, whose matrix stays on disk."""
    pytest.importorskip('h5py')
    X = adata.X.copy()
    if sparse:
        convert = getattr(pytest.importorskip('scipy.sparse'), sparse)
        adata.X = convert(X)
        adata.layers['double'] = convert(X * 2)
    path = str(tmp_path / 'a.h5ad')
    adata.write_h5ad(path)
    b = ad.read_h5ad(path, backed='r')
    try:
        g = nhm(b, dfr='group')
        np.testing.assert_allclose(g._raw_values, X)
        g.hcluster()
        g.run()
        np.testing.assert_allclose(nhm(b[:10, :4])._raw_values, X[:10, :4])
        genes = ['gene3', 'gene1', 'gene3']
        for kw, factor in (({}, 1), ({'layer': 'double'}, 2),
                           ({'use_raw': True}, 1)):
            g = nhm.from_anndata(b, var_names=genes, **kw)
            np.testing.assert_allclose(g._raw_values,
                                       X[:, [3, 1, 3]] * factor)
    finally:
        b.file.close()


def test_repeated_var_names(adata):
    adata.var_names = ['a', 'a'] + list(adata.var_names[2:])
    with pytest.raises(ValueError, match='not unique'):
        nhm.from_anndata(adata, var_names=['a'])
    assert nhm.from_anndata(adata, var_names=['gene3']).size == (24, 1)
