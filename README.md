![Logo](https://raw.githubusercontent.com/xuesoso/nheatmap/main/logo.png)

# nheatmap
Inspired by pheatmap in R, this plotting tool aims to enable multi-level heatmap with the option to perform hierarchical clustering. The goal is to develop a python plotting package that is both intuitive in usage and extensive in plotting configuration.

![Example](https://raw.githubusercontent.com/xuesoso/nheatmap/main/examples/example1.png)

## Features
- Hierarchical clustering of rows and columns with dendrograms (single, complete, average, weighted, centroid, median and ward linkage; euclidean, correlation, cosine and other metrics; optional optimal leaf ordering). Implemented in pure NumPy, with scipy-compatible linkage matrices.
- Annotation tracks on the left / top (and right / bottom) of the heatmap, with automatic colorbars and legends for numerical and categorical values.
- Cutting of the heatmap into clusters or groups, separated by gaps, and clustering within groups.
- Bottom and right panels, drawn as color strips, bar, line or scatter plots.
- Highlighting of individual rows / columns.
- Predictable sizes: every element (heatmap or cell, tracks, dendrograms, colorbars, spacing) is set in inches and the figure is sized to fit them.
- Accepts pandas DataFrames, NumPy arrays and AnnData objects.

![Example](https://raw.githubusercontent.com/xuesoso/nheatmap/main/examples/example2.png)

## Requirements
- `python >= 3.8`
- `numpy >= 1.17`
- `matplotlib >= 3.1`

Optional:
- `pandas`: to pass DataFrames (also used by the tutorial).
- `anndata`: to plot AnnData objects. It is never imported by nheatmap; AnnData objects are simply recognised when passed in.

The test suite runs on Python 3.8 to 3.14, numpy 1.17 to 2.x and matplotlib 3.1 to 3.11.

## Installation
- Option 1 via pip:
```bash
pip install nheatmap
```

- Option 2 via github:
```bash
git clone https://github.com/xuesoso/nheatmap
cd nheatmap
pip install .
```

- Development environment with [uv](https://docs.astral.sh/uv/) (Python version pinned in `.python-version`):
```bash
uv sync                    # package + test dependencies (pytest, pandas, scipy, anndata)
uv sync --group notebook   # also ipykernel, to run tutorial.ipynb
```

## Usage
```python
from nheatmap import nhm

g = nhm(data=df, dfr=row_annotations, dfc=column_annotations,
        cmaps={'cell type': 'Paired'}, figsize=(8, 8))
g.hcluster(method='average', metric='correlation', optimal_ordering=True,
           cut_rows=3)
fig, plots = g.run(highlight_rows=['sample 3'], save='heatmap.pdf')
```

AnnData:
```python
g = nhm.from_anndata(adata, var_names=marker_genes, obs_keys=['n_genes'],
                     groupby='leiden', figsize=(8, 8))
g.hcluster(row_cluster=False)
fig, plots = g.run()
```

### Clustering options
```python
g.hcluster(row_groups='cell type')                  # cluster within each group
g.hcluster(row_method='ward', col_metric='cosine')  # separate settings per axis
g.hcluster(row_linkage=Z)                           # precomputed tree (scipy format)
```

### Annotation labels
Annotations with an index are matched to the data by label, in any order. A partial or ambiguous match raises an error. Pass a dict of arrays to align by position.

### Sizing
Sizes are in inches and do not depend on the figure size. By default the figure is
sized to its contents, so each element is exactly as large as requested:
```python
g = nhm(data=df, dfr=dfr, dfc=dfc,
        cell_size=0.2,                      # or heatmap_size=(4, 4) (the default)
        track_size={'cell type': 0.3},      # color strips (default 0.2), per key or for all
        panel_size=0.8,                     # bar / line / scatter panels
        dendrogram_size=(0.8, 0.6),         # row dendrogram width, column dendrogram height
        colorbar_size=(0.15, 1.0), spacing=0.04, gap_size=0.06, margin=0.05)
fig, plots = g.run()
print(g.describe_layout())                  # size and position of every element
```
- `figsize=(w, h)` fixes the figure size; only the heatmap (in each dimension not set by `heatmap_size` / `cell_size`) changes to fill it. If the elements do not fit, the figure is enlarged with a warning.
- `figsize=(w, h), fit='scale'` scales the whole layout, fonts included, to fit the figure.
- `run(save=...)` writes a file of exactly `g.layout['figsize']` inches (`tight=True` crops it instead).

- [Check here](https://github.com/xuesoso/nheatmap/blob/main/tutorial.ipynb) for a tutorial on usage. The same tutorial is available as a script, `tutorial.py`, which saves every figure to `./tutorial_figures` (`python tutorial.py [output_dir]`).

## Testing
```bash
uv sync && uv run pytest
# or: pip install pytest pandas scipy anndata && python -m pytest
```
pandas, scipy and anndata only enable optional tests; the core suite needs only numpy and matplotlib.

## To-do
- [X] Documentation of the code
- [X] Cutting of heatmap
- [X] Bottom panel plots
- [X] Enable usage of AnnData structure
- [X] Highlight individual rows / columns

## Other plotting tools
- [DensityPlot](https://github.com/xuesoso/DensityPlot)
