# ---
# nheatmap tutorial
#
# Run as a script:      python tutorial.py [output_dir] [--update-examples]
# or open it as a notebook in VS Code / Jupytext (cells are marked "# %%"),
# or use the equivalent tutorial.ipynb.
#
# The script saves every figure to ``output_dir`` (default:
# ./tutorial_figures). ``--update-examples`` also refreshes the images used
# in the README (examples/example1.png and examples/example2.png).
#
# Requirements: nheatmap (numpy + matplotlib) and pandas. The AnnData section
# runs only if anndata is installed.
# ---

# %% [markdown]
# # nheatmap
# Multi-level heatmaps with hierarchical clustering, annotation tracks,
# cuts, bottom / side panels and highlights.

# %% [markdown]
# ## Load library

# %%
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

try:
    get_ipython  # noqa: F821  (defined inside Jupyter / IPython)
    INTERACTIVE = True
except NameError:
    INTERACTIVE = False
    matplotlib.use('Agg')  # running as a script: save figures to files
import matplotlib.pyplot as plt  # noqa: E402

from nheatmap import cluster, nhm, scripts  # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith('-')] \
    if not INTERACTIVE else []
OUT = ARGS[0] if ARGS else 'tutorial_figures'
UPDATE_EXAMPLES = '--update-examples' in sys.argv and not INTERACTIVE


def show(fig, name):
    """Display the figure in a notebook, or save it when run as a script."""
    if INTERACTIVE:
        plt.show()
    else:
        os.makedirs(OUT, exist_ok=True)
        fig.savefig(os.path.join(OUT, name + '.png'), dpi=200)
        plt.close(fig)


print('nheatmap', nhm.__version__)

# %% [markdown]
# ## Generate data
# `simulate_data` returns a samples x genes DataFrame of log-counts. We
# annotate the samples (rows) and genes (columns) with a PCA computed with
# numpy and with clusters from nheatmap's own (numpy-only) hierarchical
# clustering module.

# %%
np.random.seed(0)
df = scripts.simulate_data(nrows=120)
nrows, ncols = df.shape

centred = df.values - df.values.mean(axis=0)
U, S, Vt = np.linalg.svd(centred, full_matrices=False)

dfr = pd.DataFrame({'PC1': U[:, 0] * S[0]}, index=df.index)
dfr['cell cluster'] = cluster.fcluster(
    cluster.linkage(df.values, method='ward'), 12).astype(str)

dfc = pd.DataFrame({'PC score': Vt[0]}, index=df.columns)
dfc['gene cluster'] = cluster.fcluster(
    cluster.linkage(df.values.T, method='ward'), 8).astype(str)
dfc['PC score 2'] = Vt[1]

## A smaller subset of the larger data
dfsmall = df.iloc[:20, :10]
dfrsmall = dfr.iloc[:20]
dfcsmall = dfc.iloc[:10]

# %% [markdown]
# ### Inspect the structure of the data

# %%
df.head()

# %%
dfr.head()

# %%
dfc.head()

# %% [markdown]
# ### Define the colormaps for each annotation key (optional)
# A value can be a colormap name, a list of colours, or a
# `{category: colour}` dictionary.

# %%
cmaps = {'cell cluster': 'Paired', 'PC1': 'RdYlGn', 'gene cluster': 'inferno',
         'PC score': 'gist_heat', 'PC score 2': 'rainbow'}

# %% [markdown]
# ## Make some plots

# %%
dfsmall = dfsmall * 1000

# %%
g = nhm(data=dfsmall)
fig, plots = g.run()
show(fig, '01_basic')

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, dfc=dfcsmall, figsize=(6, 6),
        linewidths=0, cmaps=cmaps)
fig, plots = g.run()
show(fig, '02_annotations')

# %% [markdown]
# ### Changing the colormap of the center heatmap with `cmapCenter`

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, dfc=dfcsmall, figsize=(6, 6),
        linewidths=0, cmaps=cmaps, cmapCenter='RdBu')
fig, plots = g.run()
show(fig, '03_cmap_center')

# %% [markdown]
# ### Hierarchical clustering
# `hcluster()` clusters rows and columns (average linkage, euclidean
# distance by default). Dendrogram branches below `color_threshold` are
# coloured by cluster ('default' is 70% of the tree height, as in scipy).

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, dfc=dfcsmall, figsize=(6, 6),
        linewidths=0, cmaps=cmaps, cmapCenter='RdBu')
g.hcluster()
fig, plots = g.run(rdendrogram_args={'color_threshold': 'default'})
show(fig, '04_hcluster')

# %% [markdown]
# The clustered order and the linkage matrices (scipy format) are stored on
# the object.

# %%
g.data.columns[g.corder]

# %%
g.rlinkage.shape

# %%
## Flat clusters from the row tree (scipy's fcluster also accepts g.rlinkage)
cluster.fcluster(g.rlinkage, 3)

# %% [markdown]
# ### Having the ytick labels shown is a little crowded, so let's hide them.

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, dfc=dfcsmall, figsize=(6, 6),
        linewidths=0, cmaps=cmaps, showyticks=False)
fig, plots = g.run()
show(fig, '05_no_yticks')

# %% [markdown]
# ### Plot the larger dataframe and show all the colorbars and legends.

# %%
g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 10), linewidths=0,
        showxticks=False, cmaps=cmaps)
fig, plots = g.run()
show(fig, '06_large')

# %% [markdown]
# ### Add an additional annotation on the fly

# %%
dfc['New metadata'] = np.random.rand(dfc.shape[0])

# %%
g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 10), linewidths=0,
        cmaps=cmaps, showxticks=False)
g.hcluster()
fig, plots = g.run()
show(fig, '07_new_metadata')

# %% [markdown]
# ### Pass parameters to `hcluster` to optimise the clustering
# `optimal_ordering=True` flips branches so that similar leaves are adjacent.

# %%
g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 10), linewidths=0,
        cmaps=cmaps, showxticks=False)
g.hcluster(optimal_ordering=True)
fig, plots = g.run()
show(fig, '08_optimal_ordering')

# %% [markdown]
# ### Adding colours to the dendrogram

# %%
rdendrogram_args = {'color_threshold': 0.17}

# %%
g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 10), linewidths=0,
        cmaps=cmaps, showxticks=False)
g.hcluster(method='single', metric='cosine', optimal_ordering=True)
fig, plots = g.run(rdendrogram_args=rdendrogram_args)
show(fig, '09_dendrogram_colors')
if UPDATE_EXAMPLES:
    fig.savefig('./examples/example1.png', dpi=100)

# %%
g.data.index[g.rorder]

# %% [markdown]
# ### The dendrogram details can be extracted
# Same keys as scipy's `dendrogram` output; coordinates are in heatmap cell
# units.

# %%
row_dendrogram = g.rdendrogram
col_dendrogram = g.cdendrogram
sorted(row_dendrogram.keys())

# %%
np.unique(row_dendrogram['color_list'])

# %% [markdown]
# ### Adding back the yticks spaces out the colorbars automatically

# %%
g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 20), linewidths=0,
        cmaps=cmaps, showxticks=False, showyticks=True)
g.hcluster(optimal_ordering=True)
fig, plots = g.run()
show(fig, '10_yticks')

# %% [markdown]
# ## New in 0.2
# ### Cutting the heatmap
# `cut_rows` / `cut_cols` split the dendrograms into *k* clusters separated
# by gaps (like pheatmap's `cutree_rows`). The labels are stored in
# `row_clusters` / `col_clusters`, numbered from the top / left.

# %%
g = nhm(data=df, dfr=dfr[['PC1']], dfc=dfc[['PC score']], figsize=(8, 8),
        showxticks=False, showyticks=False, cmaps=cmaps)
g.hcluster(method='ward', optimal_ordering=True, cut_rows=3, cut_cols=4)
fig, plots = g.run()
show(fig, '11_cut')
pd.Series(g.row_clusters, index=df.index).value_counts().sort_index()

# %% [markdown]
# Gaps can also be placed by hand (`gaps_row` / `gaps_col`, after the given
# number of rows / columns), or wherever an annotation changes value. Here
# samples are sorted by cluster and separated by gaps.

# %%
g = nhm(data=df, dfr=dfr[['cell cluster', 'PC1']], figsize=(7, 8),
        rorder='cell cluster', gaps_col=[18, 36, 54], showxticks=False,
        showyticks=False, cmaps=cmaps)
g.cut(rows='cell cluster')
fig, plots = g.run()
show(fig, '12_cut_by_annotation')

# %% [markdown]
# ### Bottom and right panels
# Annotations can go below (`bcolumns`) or to the right (`rrows`) of the
# heatmap. Numerical annotations can be drawn as `'bar'`, `'line'` or
# `'scatter'` panels instead of colour strips with `track_kinds`.

# %%
dfc['mean expression'] = df.mean(axis=0)
dfc['detection rate'] = (df > 2).mean(axis=0)
dfr['total'] = df.sum(axis=1)

g = nhm(data=df, dfr=dfr, dfc=dfc, figsize=(10, 10), cmaps=cmaps,
        lrows=['cell cluster', 'PC1'], rrows=['total'],
        tcolumns=['gene cluster'],
        bcolumns=['mean expression', 'detection rate'],
        track_kinds={'mean expression': 'bar', 'detection rate': 'line',
                     'total': 'bar'},
        showxticks=False, showyticks=False)
g.hcluster(optimal_ordering=True)
fig, plots = g.run()
show(fig, '13_bottom_right_panels')
if UPDATE_EXAMPLES:
    fig.savefig('./examples/example2.png', dpi=100)

# %% [markdown]
# ### Highlighting rows and columns
# Pass labels (or a boolean mask) to `highlight_rows` / `highlight_cols`.
# Box properties go to `hiy_args` (rows) and `hix_args` (columns).

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, figsize=(6, 6), cmaps=cmaps)
g.hcluster()
fig, plots = g.run(highlight_rows=['sample 3', 'sample 7', 'sample 12'],
                   highlight_cols=['gene 2'],
                   hiy_args={'edgecolor': 'red', 'linewidth': 2},
                   hix_args={'edgecolor': 'tab:orange', 'linestyle': '--'})
show(fig, '14_highlight')

# %% [markdown]
# ### Z-scoring and a centred diverging colormap
# `scale='row'` z-scores each row (as pheatmap's `scale`), and
# `center_args={'mid': 0}` centres the colormap on 0.

# %%
g = nhm(data=df, dfr=dfr[['cell cluster']], figsize=(8, 8), scale='row',
        cmapCenter='RdBu_r', showxticks=False, showyticks=False, cmaps=cmaps)
g.hcluster(method='average', metric='correlation', optimal_ordering=True)
fig, plots = g.run(center_args={'mid': 0, 'min': -3, 'max': 3,
                                'cbar_title': 'z-score'})
show(fig, '15_zscore')

# %% [markdown]
# ### Plain numpy input, custom category colours and missing values
# pandas is optional: pass a 2-D array with `row_labels` / `col_labels` and
# annotations as a dictionary of arrays. Missing values are drawn in
# `na_color`.

# %%
values, row_labels, col_labels = scripts.simulate_data(
    nrows=30, ncols=15, as_frame=False, random_state=1)
values[3, 4] = np.nan
batch = np.array(['A', 'B', None] * 10, dtype=object)
g = nhm(data=values, row_labels=row_labels, col_labels=col_labels,
        dfr={'batch': batch, 'quality': np.linspace(0, 1, 30)},
        cmaps={'batch': {'A': 'tab:orange', 'B': 'tab:purple'}},
        na_color='lightgrey', figsize=(6, 7))
## Note: hcluster() requires complete data, so impute missing values first
## if you want to cluster.
fig, plots = g.run()
show(fig, '16_numpy_input')

# %% [markdown]
# ### Accessing the axes
# `g.axes` gives named access to every panel, for further customisation.

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, figsize=(6, 6), cmaps=cmaps)
g.hcluster()
fig, plots = g.run()
g.axes['col_dendrogram'].set_title('Customised title', fontsize=12)
g.axes['row_dendrogram'].set_facecolor('#f5f5f5')
g.axes['row_dendrogram'].patch.set_alpha(1)
show(fig, '17_axes')
sorted(g.axes)

# %% [markdown]
# ### Controlling element sizes
# Every element has its own size in inches, independent of the figure size:
# `heatmap_size` or `cell_size` for the heatmap, `track_size` for color
# strips, `panel_size` for bar / line / scatter panels (both accept a
# `{key: size}` dict), `dendrogram_size`, `colorbar_size`, `spacing`,
# `gap_size` and `margin`. Without `figsize`, the figure is sized to its
# contents, so every element is exactly as large as requested.
# `describe_layout()` lists the size and position of every element.

# %%
g = nhm(data=dfsmall, dfr=dfrsmall, dfc=dfcsmall, cmaps=cmaps,
        cell_size=0.25,                     # each cell is 0.25 x 0.25 inch
        track_size={'cell cluster': 0.35},  # thicker strip for one key
        track_kinds={'PC1': 'bar'}, panel_size=0.6,
        dendrogram_size=(0.6, 0.4),         # (row width, column height)
        colorbar_size=(0.12, 0.8))
g.hcluster()
fig, plots = g.run()
show(fig, '19_sizes')
print(g.describe_layout())

# %% [markdown]
# With `figsize`, only the heatmap is resized to fill the figure; the
# annotation tracks, dendrograms and colorbars keep their sizes.

# %%
g = nhm(data=df, dfr=dfr[['cell cluster', 'PC1']],
        dfc=dfc[['gene cluster', 'PC score']], cmaps=cmaps, figsize=(9, 5),
        showxticks=False, showyticks=False)
g.hcluster()
fig, plots = g.run()
show(fig, '20_figsize')

# %% [markdown]
# `fit='scale'` instead scales the whole layout, fonts included, so that it
# fits in `figsize` with its proportions unchanged.

# %%
g = nhm(data=df, dfr=dfr[['cell cluster', 'PC1']],
        dfc=dfc[['gene cluster', 'PC score']], cmaps=cmaps, figsize=(5, 5),
        fit='scale', showxticks=False, showyticks=False)
g.hcluster()
fig, plots = g.run()
show(fig, '21_fit_scale')
print('scale factor: {:.2f}'.format(g.layout['scale']))

# %% [markdown]
# ### Clustering within groups
# `row_groups` / `col_groups` keep the members of each group together and
# cluster inside every group. The value is an annotation key, or an array
# with one value per row / column. Each group has its own tree, stored in
# `row_group_linkages` / `col_group_linkages`.

# %%
g = nhm(data=df, dfr=dfr[['PC1', 'cell cluster']],
        dfc=dfc[['PC score', 'gene cluster']], cmaps=cmaps,
        showxticks=False, showyticks=False)
g.hcluster(row_groups='cell cluster', col_groups='gene cluster',
           method='ward', optimal_ordering=True)
fig, plots = g.run()
show(fig, '22_groups')
{group: len(rows) for group, (rows, tree) in g.row_group_linkages.items()}

# %% [markdown]
# ### Different settings for rows and columns
# `row_method`, `row_metric`, `col_method` and `col_metric` override `method`
# and `metric` for one axis.

# %%
g = nhm(data=df, dfr=dfr[['cell cluster']], dfc=dfc[['gene cluster']],
        cmaps=cmaps, showxticks=False, showyticks=False)
g.hcluster(row_method='ward', col_method='average', col_metric='correlation')
fig, plots = g.run()
show(fig, '23_row_and_column_settings')

# %% [markdown]
# ### Using a precomputed tree
# `row_linkage` / `col_linkage` accept any linkage matrix in scipy's format.
# This is one way to cluster data with missing values: compute the tree from
# imputed values, and plot the original ones.

# %%
incomplete = df.iloc[:30, :15].copy()
incomplete.iloc[[2, 7, 11, 20], [1, 4, 9, 13]] = np.nan
imputed = incomplete.fillna(incomplete.mean())
g = nhm(data=incomplete, cell_size=(0.25, 0.15))
g.hcluster(row_linkage=cluster.linkage(imputed.values, method='ward'),
           col_linkage=cluster.linkage(imputed.values.T, method='ward'),
           cut_rows=3)
fig, plots = g.run()
show(fig, '24_precomputed_tree')

# %% [markdown]
# ### Annotations are aligned by label
# Annotations may be in a different order from the data: they are matched by
# label. If only some labels match, an error is raised rather than risking
# values on the wrong rows.

# %%
shuffled = dfrsmall.iloc[::-1]
g = nhm(data=dfsmall, dfr=shuffled)
print('aligned:', np.array_equal(g.row_tracks['PC1'].values,
                                 dfrsmall['PC1'].values))

try:
    nhm(data=dfsmall, dfr=shuffled.rename(index={'sample 1': 'Sample 1'}))
except ValueError as error:
    print(error)

# %% [markdown]
# ### Matrices with more rows than pixels
# When cells are smaller than a pixel, the cells sharing a pixel are averaged
# so that none is skipped. Below, 2000 rows contain 12 thin bands of 3 rows.
# With averaging, all of them are drawn, in the colour of the mean value of
# their pixel: the more rows share a pixel, the fainter a single row gets, so
# use a taller heatmap or a higher dpi to see individual rows.
# `center_args={'interpolation': 'nearest'}` turns averaging off: colours are
# then exact, but bands that fall between pixels disappear.

# %%
large = np.zeros((2000, 20))
for start in range(90, 2000, 161):
    large[start:start + 3] = 1
g = nhm(data=large, heatmap_size=(2.5, 3), showxticks=False)
fig, plots = g.run()
show(fig, '25_large_averaged')

# %%
fig, plots = g.run(center_args={'interpolation': 'nearest'})
show(fig, '26_large_nearest')

# %% [markdown]
# ## AnnData (optional)
# AnnData objects can be plotted directly (observations as rows) or with
# `nhm.from_anndata`, which can subset variables, pick a layer / `raw`, and
# group cells by an `obs` column. `row_groups` then clusters the cells within
# each group.

# %%
try:
    import anndata
except ImportError:
    anndata = None
    print('anndata is not installed; skipping this section.')

if anndata is not None:
    obs = dfr[['cell cluster', 'PC1']].copy()
    obs['cell cluster'] = pd.Categorical(
        obs['cell cluster'],
        categories=sorted(obs['cell cluster'].unique(), key=int))
    adata = anndata.AnnData(X=df.values, obs=obs,
                            var=dfc[['gene cluster']].copy())
    marker_genes = ['gene {}'.format(i) for i in (1, 2, 3, 19, 20, 21, 37,
                                                  38, 39, 55, 57, 59)]
    g = nhm.from_anndata(adata, var_names=marker_genes, obs_keys='PC1',
                         var_keys='gene cluster', groupby='cell cluster',
                         figsize=(7, 8), showyticks=False,
                         cmaps={'cell cluster': 'Paired',
                                'gene cluster': 'inferno'})
    g.hcluster(row_groups='cell cluster')
    fig, plots = g.run()
    show(fig, '18_anndata')

# %% [markdown]
# ## Saving figures
# `run(save=...)` writes the figure (any matplotlib format) at exactly the
# size given by `g.layout['figsize']` (pass `tight=True` to crop it). With
# `linewidths=0` the heatmap is embedded as an image, which keeps vector
# files small and fast even for large matrices.

# %%
if not INTERACTIVE:
    g = nhm(data=df, dfr=dfr[['cell cluster']], figsize=(6, 6),
            showxticks=False, showyticks=False, cmaps=cmaps)
    g.hcluster()
    g.run(save=os.path.join(OUT, '27_saved.pdf'))
    plt.close('all')
    print('Figures written to', os.path.abspath(OUT))
