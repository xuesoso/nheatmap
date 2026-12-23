"""
nheatmap: multi-level heatmaps with hierarchical clustering and annotation
tracks, inspired by pheatmap in R.

Only numpy and matplotlib are required. pandas DataFrames and AnnData objects
are accepted when those packages are installed, but neither is imported.
"""
import difflib
import warnings
from collections.abc import Mapping

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, is_color_like
from matplotlib.patches import Patch, Rectangle

from . import cluster as _cluster
from ._utils import (Track, as_matrix, as_tracks, category_colors, get_cmap,
                     is_anndata, is_cmap_like, is_dataframe, listed_cmap,
                     with_bad,
                     resolve_order, scale_values, sort_order, text_extent,
                     to_dense)

__all__ = ['nheatmap', 'MidpointNormalize', 'MathTextSciFormatter',
           'FormatScalarFormatter']

_TRACK_KINDS = ('heatmap', 'bar', 'line', 'scatter')
_KIND_ALIASES = {'strip': 'heatmap', 'color': 'heatmap', 'colour': 'heatmap',
                 'barplot': 'bar', 'plot': 'line', 'points': 'scatter'}
_DENDRO_KEYS = ('color_threshold', 'above_threshold_color',
                'link_color_func', 'colors', 'color', 'linewidth',
                'linewidths')
# Cells smaller than this (inches) may be smaller than a pixel: average them
# instead of letting the renderer skip some.
_SMALL_CELL = 1.0 / 72
_CENTER_KEYS = ('min', 'max', 'mid', 'vmin', 'vmax', 'vcenter', 'cbar_title')


class MidpointNormalize(Normalize):
    """
    Piecewise-linear normalisation mapping ``vmin``, ``vcenter`` and ``vmax``
    to 0, 0.5 and 1. Useful to centre a diverging colormap on a value.
    """

    def __init__(self, vmin=None, vmax=None, vcenter=None, clip=False):
        self.vcenter = vcenter
        Normalize.__init__(self, vmin, vmax, clip)

    def _anchors(self):
        vmin, vmax = float(self.vmin), float(self.vmax)
        vcenter = (0.5 * (vmin + vmax) if self.vcenter is None
                   else float(self.vcenter))
        # Slopes of the two linear pieces (guarding degenerate ranges).
        lo = 0.5 / (vcenter - vmin) if vcenter > vmin else 0.0
        hi = 0.5 / (vmax - vcenter) if vmax > vcenter else 0.0
        return vcenter, lo, hi

    def __call__(self, value, clip=None):
        if clip is None:
            clip = self.clip
        result, is_scalar = self.process_value(value)
        self.autoscale_None(result)
        vcenter, lo, hi = self._anchors()
        data = np.ma.getdata(result).astype(float)
        # Piecewise linear, extrapolated beyond [vmin, vmax] so that
        # colorbar axes and over / under colours behave correctly.
        d = data - vcenter
        with np.errstate(invalid='ignore'):  # NaNs are masked below
            out = 0.5 + np.where(d < 0, d * lo, d * hi)
        if clip:
            out = np.clip(out, 0.0, 1.0)
        mask = np.ma.getmaskarray(result) | np.isnan(data)
        out = np.ma.masked_array(out, mask=mask)
        return out[0] if is_scalar else out

    def inverse(self, value):
        vcenter, lo, hi = self._anchors()
        v = np.asarray(value, dtype=float) - 0.5
        with np.errstate(divide='ignore', invalid='ignore'):
            out = vcenter + np.where(v < 0, v / (lo or np.inf),
                                     v / (hi or np.inf))
        return out


class MathTextSciFormatter(mticker.Formatter):
    '''
    Format ticks in scientific notation as "a x 10^b" (mathtext) instead of
    "ae+b".

    fmt: printf-style format, e.g. "%1.2e".
    Usage = ax.yaxis.set_major_formatter(MathTextSciFormatter("%1.2e"))
    '''

    def __init__(self, fmt="%1.2e"):
        self.fmt = fmt

    def __call__(self, x, pos=None):
        s = self.fmt % x
        if 'e' not in s:
            return "${}$".format(s)
        significand, exp = s.split('e')
        significand = significand.rstrip('.')
        sign = exp[0].replace('+', '')
        exponent = exp[1:].lstrip('0')
        if exponent:
            exponent = '10^{%s%s}' % (sign, exponent)
        if significand and exponent:
            s = r'%s{\times}%s' % (significand, exponent)
        else:
            s = r'%s%s' % (significand, exponent)
        return "${}$".format(s)


class FormatScalarFormatter(mticker.ScalarFormatter):
    """ScalarFormatter with a fixed printf-style format (kept for
    backwards compatibility)."""

    def __init__(self, fformat="%1.1f", offset=True, mathText=True):
        self.fformat = fformat
        mticker.ScalarFormatter.__init__(self, useOffset=offset,
                                         useMathText=mathText)

    def _set_format(self, *args, **kwargs):
        self.format = self.fformat
        if self._useMathText:
            self.format = r'$\mathdefault{%s}$' % self.format


class _AxisLayout:
    """Cell coordinates along one axis, with optional gaps between groups.

    Cell ``i`` spans ``[starts[i], starts[i] + 1)`` in data units; a gap
    adds ``gap`` units after each position listed in ``gaps``.
    """

    def __init__(self, n, gaps=(), gap=0.0):
        self.n = int(n)
        self.gaps = sorted({int(g) for g in gaps if 0 < int(g) < n})
        self.gap = float(gap) if self.gaps else 0.0
        shift = np.zeros(self.n)
        for g in self.gaps:
            shift[g:] += self.gap
        self.starts = np.arange(self.n) + shift
        self.centers = self.starts + 0.5
        self.total = self.n + self.gap * len(self.gaps)
        bounds = [0] + self.gaps + [self.n]
        self.segments = list(zip(bounds[:-1], bounds[1:]))

    def edges(self, lo, hi):
        return self.starts[lo] + np.arange(hi - lo + 1)


def _imshow_averaged(ax, block, cell, discrete, kw):
    """``imshow`` for cells smaller than a pixel in at least one dimension.

    matplotlib's 'antialiased' filter averages the cells sharing a pixel, but
    smooths both dimensions. The cells of the other dimension are therefore
    subdivided to ~0.01 inch, which keeps their edges sharp.
    """
    if discrete:
        ## Average colours, not category codes.
        block = kw['cmap'](kw['norm'](block), bytes=True)
        kw = {k: v for k, v in kw.items() if k not in ('cmap', 'norm')}
    for axis, size in ((1, cell[0]), (0, cell[1])):
        if size >= _SMALL_CELL:
            room = max(1, 20000000 // block.size)
            block = block.repeat(min(int(np.ceil(size / 0.01)), room),
                                 axis=axis)
    try:
        art = ax.imshow(block, interpolation='antialiased', **kw)
    except ValueError:  # matplotlib < 3.2
        art = ax.imshow(block, interpolation='hanning', resample=True, **kw)
    if not discrete and 'interpolation_stage' not in kw and \
            hasattr(art, 'set_interpolation_stage'):
        ## Average values, so that the colours stay on the colorbar.
        art.set_interpolation_stage('data')
    return art


class nheatmap():
    def __init__(self, data, lrows=None, rrows=None, tcolumns=None,
                 figsize=None, bcolumns=None, sub_title_font_size=10,
                 widths=None, heights=None, dfr=None, dfc=None,
                 edgecolors='k', rorder=None, corder=None,
                 rorder_ascending=True, corder_ascending=True, border=True,
                 linewidths=None, wspace=None, hspace=None, xrot=45, yrot=0,
                 tick_size=None, cmapCenter='viridis', cmapDiscrete='tab20b',
                 rdendrogram_size=1, cdendrogram_size=1, srot=None,
                 cmaps=None, showxticks=None, showyticks=None,
                 show_cbar=True, row_labels=None, col_labels=None,
                 scale=None, track_kinds=None, track_size=None,
                 panel_size=None, gaps_row=None, gaps_col=None,
                 gap_size=0.06, na_color='#d9d9d9', layer=None,
                 use_raw=False, heatmap_size=None, cell_size=None,
                 dendrogram_size=None, colorbar_size=None, spacing=None,
                 margin=0.05, fit=None):
        """
        ## Inspired by pheatmap in R, this plotting tool aims to enable multi-level heatmap with the option to perform hierarchical clustering. The goal is to develop a python plotting package that is both intuitive in usage and extensive in plotting configuration.

        Parameters
        ----------
        data : pandas DataFrame, 2-D array-like or AnnData
            The values to plot in the center heatmap. Hierarchical clustering
            is also performed on these values. Sparse matrices are densified.
            For AnnData, ``adata.X`` (or ``layer`` / ``use_raw``) is plotted
            with observations as rows and variables as columns; see also
            :meth:`from_anndata`.
        dfr : DataFrame, Series, dict of 1-D arrays, or list of keys, optional
            Row annotations (one entry per row of ``data``). When both the
            data and ``dfr`` carry labels (e.g. DataFrame indices) the
            annotations are aligned by label, so ``dfr`` may be in a
            different order or contain extra rows; otherwise they are
            aligned by position. With AnnData data, a key or list of keys of
            ``adata.obs`` (or True for all of them).
        dfc : DataFrame, Series, dict of 1-D arrays, or list of keys, optional
            Column annotations, as ``dfr`` (``adata.var`` for AnnData).
        lrows : list, optional
            Keys of ``dfr`` to plot on the left, from left to right. Defaults
            to all columns of ``dfr`` not in ``rrows``, in reverse order (the
            first column sits next to the heatmap).
        rrows : list, optional
            Keys of ``dfr`` to plot on the right of the heatmap.
        tcolumns : list, optional
            Keys of ``dfc`` to plot on top, from top to bottom. Defaults to
            all columns of ``dfc`` not in ``bcolumns``.
        bcolumns : list, optional
            Keys of ``dfc`` to plot below the heatmap (bottom panels), from
            the heatmap downwards.
        figsize : tuple, optional
            The figure size in inches. By default (None) the figure is sized
            to its contents: every element keeps exactly its requested size
            (see *Sizing* below). When given, only the heatmap is resized to
            fill the figure (in each dimension that ``heatmap_size`` /
            ``cell_size`` leave free); see also ``fit``.
        rorder, corder : str or array-like, optional
            Row / column display order: a key of ``dfr`` / ``dfc`` to sort
            by, or an array of positions or labels (a subset is allowed).
            Overridden by :meth:`hcluster`.
        rorder_ascending, corder_ascending : bool, optional
            Sort direction when ``rorder`` / ``corder`` is a key.
        xrot : float, optional
            Rotation of the x tick labels. Defaults to '45' degree.
        yrot : float, optional
            Rotation of the y tick labels. Defaults to '0' degree.
        srot : float, optional
            Rotation of the titles of the left / right side plots. Defaults
            to 0 when the title fits within its side plot, otherwise 90.
        cmapCenter : str or Colormap, optional
            Colormap of the center heatmap. Defaults to 'viridis'.
        cmapDiscrete : str or Colormap, optional
            Default colormap for categorical side plots. Defaults to
            'tab20b'.
        cmaps : dict, optional
            Maps side-plot keys to a colormap name / object, a list of
            colours, or a dictionary ``{category: color}``. For 'bar',
            'line' and 'scatter' tracks the value may be a single colour.
        showxticks, showyticks : bool, optional
            Whether to show the tick labels of the center plot. By default
            they are shown when there are at most 100 columns / rows.
        show_cbar : bool, optional
            Whether to show colorbars and legends on the right-hand side.
            Defaults to 'True'.

        Sizing
        ------
        All sizes are in inches and never depend on ``figsize`` (except the
        heatmap when ``figsize`` is given and its size is left free). Text
        (tick labels, titles, legends) is measured from the font sizes.
        After :meth:`run`, ``layout`` holds the position and size of every
        element and :meth:`describe_layout` prints them.

        heatmap_size : float or (width, height), optional
            Size of the center heatmap, gaps included. Defaults to 4 x 4
            when ``figsize`` is not given. Either entry may be None.
        cell_size : float or (width, height), optional
            Size of one heatmap cell; the heatmap is then ``n_cols * width``
            (+ gaps) by ``n_rows * height``. Exclusive with
            ``heatmap_size``. Either entry may be None.
        track_size : float or dict, optional
            Thickness of color-strip side plots. A dict maps keys to
            thicknesses (others use the default). Defaults to 0.2.
        panel_size : float or dict, optional
            Thickness of 'bar' / 'line' / 'scatter' side plots, as
            ``track_size``. Defaults to 0.8.
        dendrogram_size : float or (row, column), optional
            Width of the row dendrogram and height of the column
            dendrogram. Defaults to 0.8.
        rdendrogram_size, cdendrogram_size : float, optional
            Multipliers of ``dendrogram_size`` for the row / column
            dendrogram. Default to 1.
        colorbar_size : (width, height), optional
            Size of each colorbar. Defaults to (0.15, 1.0).
        spacing : float or (horizontal, vertical), optional
            Space between adjacent panels. Defaults to 0.04.
        gap_size : float, optional
            Size of the gaps between row / column groups. Defaults to 0.06.
        margin : float, optional
            Blank border around the figure. Defaults to 0.05.
        fit : {None, 'scale'}, optional
            With 'scale', the whole layout (sizes and font sizes) is scaled
            uniformly so that it fits ``figsize``, keeping its proportions.
            Requires ``figsize``.

        Other parameters
        ----------------
        row_labels, col_labels : array-like, optional
            Labels for the rows / columns (override DataFrame labels).
        scale : {None, 'row', 'column'}, optional
            Z-score the rows or columns before plotting and clustering.
        track_kinds : dict, optional
            Maps numerical side-plot keys to 'heatmap' (default color strip),
            'bar', 'line' or 'scatter'.
        gaps_row, gaps_col : list of int, optional
            Insert a gap after these numbers of displayed rows / columns
            (as in pheatmap). See also :meth:`cut`.
        na_color : color, optional
            Colour of missing values. Defaults to light grey.
        layer : str, optional
            AnnData layer to plot instead of ``adata.X``.
        use_raw : bool, optional
            Plot ``adata.raw`` instead of ``adata.X``.
        sub_title_font_size : float, optional
            Font size of titles and legends. Defaults to 10.
        tick_size : float, optional
            Font size of the tick labels.
        linewidths : float, optional
            Width of the cell borders. By default 1 for at most 100 rows /
            columns, and 0 for larger data or when the cells are smaller
            than ~0.12 inch. With 0 the heatmap is drawn as an image, which
            is much faster and keeps vector files small.
        edgecolors : color, optional
            Colour of the cell borders.
        border : bool, optional
            Whether to draw a frame around the plots.
        wspace, hspace : deprecated
            Spacing in units of 0.6 inch; use ``spacing`` instead.
        widths, heights : deprecated
            Ignored; the layout is computed automatically.
        """
        if widths is not None or heights is not None:
            warnings.warn("'widths' and 'heights' are deprecated and ignored; "
                          "the layout is computed automatically.",
                          DeprecationWarning, stacklevel=2)
        self.data = data
        self.adata = None
        if is_anndata(data):
            self.adata = data
            values, row_labels_, col_labels_, obs, var = _anndata_parts(
                data, layer=layer, use_raw=use_raw)
            row_labels = row_labels_ if row_labels is None else row_labels
            col_labels = col_labels_ if col_labels is None else col_labels
            dfr = _anndata_meta(obs, dfr, 'obs')
            dfc = _anndata_meta(var, dfc, 'var')
            data = values
        values, self.row_labels, self.col_labels, labeled = as_matrix(
            data, row_labels, col_labels)
        self._raw_values = values
        self.scale = scale
        self._values = scale_values(values, scale)
        self.size = self._values.shape
        self._set_sizes(figsize, heatmap_size, cell_size, track_size,
                        panel_size, dendrogram_size, colorbar_size, spacing,
                        wspace, hspace, gap_size, margin, fit)
        self.sub_title_font_size = sub_title_font_size
        self.tick_size = tick_size
        self.dfr = dfr
        self.dfc = dfc
        self.border = border
        self.edgecolors = edgecolors
        ## None: borders of width 1 for at most 100 rows / columns, dropped
        ## automatically when the cells are too small to show them.
        self.linewidths = linewidths
        self._linewidths = linewidths
        self.xrot = xrot
        self.yrot = yrot
        self.side_plot_label_rot = srot
        self.cmaps = dict(cmaps) if cmaps else {}
        self.show_cbar = show_cbar
        self.default_cmaps = {'center': cmapCenter, 'discrete': cmapDiscrete}
        self.na_color = na_color
        self.track_kinds = {}
        for k, v in (track_kinds or {}).items():
            kind = _KIND_ALIASES.get(v, v)
            if kind not in _TRACK_KINDS:
                raise ValueError('Unknown track kind {!r} for {!r}; use one of '
                                 '{}.'.format(v, k, _TRACK_KINDS))
            self.track_kinds[k] = kind

        self.row_tracks = as_tracks(dfr, self.row_labels, labeled[0], 'row')
        self.col_tracks = as_tracks(dfc, self.col_labels, labeled[1],
                                    'column')
        self._check_option_keys()

        self.rrows = self._check_keys(rrows, self.row_tracks, 'rrows')
        self.bcolumns = self._check_keys(bcolumns, self.col_tracks,
                                         'bcolumns')
        if lrows is None:
            self.lrows = [k for k in self.row_tracks
                          if k not in self.rrows][::-1]
        else:
            self.lrows = self._check_keys(lrows, self.row_tracks, 'lrows')
        if tcolumns is None:
            self.tcolumns = [k for k in self.col_tracks
                             if k not in self.bcolumns]
        else:
            self.tcolumns = self._check_keys(tcolumns, self.col_tracks,
                                             'tcolumns')

        self.rorder = self._initial_order(rorder, self.row_tracks,
                                          self.row_labels, rorder_ascending,
                                          'rorder', 'obs')
        self._default_rorder = self.rorder.copy()
        self.corder = self._initial_order(corder, self.col_tracks,
                                          self.col_labels, corder_ascending,
                                          'corder', 'var')
        self._default_corder = self.corder.copy()

        self.showRdendrogram = False
        self.showCdendrogram = False
        self.rdendrogram_size = rdendrogram_size
        self.cdendrogram_size = cdendrogram_size
        self.rlinkage = None
        self.clinkage = None
        ## {group: (positions, linkage)} when clustered within groups
        self.row_group_linkages = None
        self.col_group_linkages = None
        self.rdendrogram = None
        self.cdendrogram = None
        self._dendro_sort = {}
        self.rdendrogram_args = {}
        self.cdendrogram_args = {}
        self.center_args = {}
        self.left_args = {}
        self.top_args = {}
        self.right_args = {}
        self.bottom_args = {}
        ## Hide tick labels by default when there are more than 100 of them.
        ## This can be overridden with 'showxticks' / 'showyticks'.
        self.showxticks = (self.size[1] <= 100 if showxticks is None
                           else showxticks)
        self.showyticks = (self.size[0] <= 100 if showyticks is None
                           else showyticks)
        self.gaps_row = list(gaps_row) if gaps_row is not None else []
        self.gaps_col = list(gaps_col) if gaps_col is not None else []
        self._row_cut = None
        self._col_cut = None
        self.row_clusters = None
        self.col_clusters = None
        self.cbar_data = {}
        self.legend_data = {}
        self.caxs = {}
        self.legends = {}

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_anndata(cls, adata, var_names=None, obs_keys=None,
                     var_keys=None, layer=None, use_raw=False, groupby=None,
                     **kwargs):
        """
        Build a heatmap from an AnnData object (anndata is optional and is
        not imported by nheatmap).

        Parameters
        ----------
        adata : anndata.AnnData
        var_names : list, optional
            Variables (e.g. genes) to plot as columns. Defaults to all.
        obs_keys : str or list, optional
            Columns of ``adata.obs`` shown as row annotations.
        var_keys : str or list, optional
            Columns of ``adata.var`` shown as column annotations.
        layer : str, optional
            Plot ``adata.layers[layer]`` instead of ``adata.X``.
        use_raw : bool, optional
            Plot ``adata.raw``.
        groupby : str, optional
            A categorical column of ``adata.obs``: rows are sorted by it,
            separated by gaps, and it is added to the row annotations.
        **kwargs
            Passed to :class:`nheatmap`.
        """
        if not is_anndata(adata):
            raise TypeError('adata must be an AnnData object.')
        values, rl, cl, obs, var = _anndata_parts(adata, layer=layer,
                                                  use_raw=use_raw,
                                                  var_names=var_names)
        obs_keys = _as_key_list(obs_keys)
        if groupby is not None and groupby not in obs_keys:
            obs_keys = obs_keys + [groupby]
        dfr = obs[obs_keys] if obs_keys else None
        var_keys = _as_key_list(var_keys)
        dfc = var[var_keys] if var_keys else None
        if groupby is not None:
            kwargs.setdefault('rorder', groupby)
        g = cls(data=values, row_labels=rl, col_labels=cl, dfr=dfr, dfc=dfc,
                **kwargs)
        g.adata = adata
        if groupby is not None:
            g.cut(rows=groupby)
        return g

    def _set_sizes(self, figsize, heatmap_size, cell_size, track_size,
                   panel_size, dendrogram_size, colorbar_size, spacing,
                   wspace, hspace, gap_size, margin, fit):
        """Validate and store the sizing parameters (inches)."""
        self.figsize = None if figsize is None else _pair(figsize, 'figsize',
                                                          none_ok=False)
        if heatmap_size is not None and cell_size is not None:
            raise ValueError('Give either heatmap_size or cell_size, not '
                             'both.')
        self.heatmap_size = (None if heatmap_size is None
                             else _pair(heatmap_size, 'heatmap_size'))
        self.cell_size = (None if cell_size is None
                          else _pair(cell_size, 'cell_size'))
        self.track_size = _size_spec(track_size, 'track_size')
        self.panel_size = _size_spec(panel_size, 'panel_size')
        self.dendrogram_size = _pair(
            _DEFAULT_SIZES['dendrogram'] if dendrogram_size is None
            else dendrogram_size, 'dendrogram_size', none_ok=False)
        self.colorbar_size = _pair(
            _DEFAULT_SIZES['colorbar'] if colorbar_size is None
            else colorbar_size, 'colorbar_size', none_ok=False)
        if spacing is None:
            spacing = _DEFAULT_SIZES['spacing']
        spacing = list(_pair(spacing, 'spacing', none_ok=False))
        for i, (name, value) in enumerate((('wspace', wspace),
                                           ('hspace', hspace))):
            if value is not None:
                warnings.warn("'{}' is deprecated; use 'spacing' (in "
                              "inches) instead.".format(name),
                              DeprecationWarning, stacklevel=3)
                spacing[i] = float(value) * 0.6
        self.spacing = tuple(spacing)
        self.gap_size = _nonneg(gap_size, 'gap_size')
        self.margin = _nonneg(margin, 'margin')
        if fit not in (None, 'scale'):
            raise ValueError("fit must be None or 'scale'.")
        if fit == 'scale' and self.figsize is None:
            raise ValueError("fit='scale' requires figsize.")
        self.fit = fit
        self._s = 1.0
        self.layout = None

    def _check_option_keys(self):
        """Warn about per-key options that match no annotation."""
        known = list(self.row_tracks) + list(self.col_tracks)
        for name in ('track_kinds', 'track_size', 'panel_size', 'cmaps'):
            option = getattr(self, name)
            if not isinstance(option, dict):
                continue
            for key in option:
                if key in known:
                    continue
                close = difflib.get_close_matches(
                    str(key), [str(k) for k in known if k not in option], 1,
                    0.75)
                ## One cmaps dictionary is often shared by several plots, so
                ## unused entries only matter there if they look like a typo.
                if name == 'cmaps' and not close:
                    continue
                warnings.warn('{!r} in {} is not an annotation key{}.'.format(
                    key, name, '; did you mean {!r}?'.format(close[0])
                    if close else ' (available: {})'.format(known)),
                    stacklevel=3)

    @staticmethod
    def _check_keys(keys, tracks, what):
        if keys is None:
            return []
        if isinstance(keys, str) or not np.iterable(keys):
            keys = [keys]
        keys = list(keys)
        missing = [k for k in keys if k not in tracks]
        if missing:
            raise KeyError('{} refers to unknown annotation keys {}; available '
                           'keys: {}'.format(what, missing, list(tracks)))
        return keys

    def _initial_order(self, order, tracks, labels, ascending, what, ad_attr):
        n = len(labels)
        if order is None:
            return np.arange(n)
        if isinstance(order, str):
            return sort_order(self._find_track(order, tracks, labels,
                                               ad_attr), ascending)
        return resolve_order(order, labels, what)

    def _find_track(self, key, tracks, labels, ad_attr):
        """The annotation ``key``, also looked up in adata.obs / var."""
        if key in tracks:
            return tracks[key]
        what = 'row' if ad_attr == 'obs' else 'column'
        if self.adata is not None and \
                key in getattr(self.adata, ad_attr).columns:
            return as_tracks(getattr(self.adata, ad_attr)[[key]], labels,
                             True, what)[key]
        raise KeyError('{} is not a valid key of the {} annotations'.format(
            key, what))

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------
    def make_dendrogram(self, df, method='average', metric='euclidean',
                        optimal_ordering=False, **args):
        """
        Compute the linkage tree of the rows of ``df`` and the resulting
        leaf order. The dendrogram itself is drawn by 'plot_dendrogram'.

        Parameters
        ----------
        df : DataFrame or 2-D array
            The values to cluster (rows are the observations).
        method : str, optional
            One of 'single', 'complete', 'average', 'weighted', 'centroid',
            'median', 'ward'. Defaults to 'average'.
        metric : str or callable, optional
            Distance metric, e.g. 'euclidean', 'correlation', 'cosine',
            'cityblock'. Defaults to 'euclidean'.
        optimal_ordering : bool, optional
            Minimise the distance between adjacent leaves.
        count_sort, distance_sort : bool or str, optional
            Child ordering rules, as in scipy's dendrogram.

        Returns
        -------
        linkage : numpy.ndarray
            scipy-compatible linkage matrix.
        reorder : numpy.ndarray
            Leaf order.
        """
        unknown = set(args) - {'count_sort', 'distance_sort'}
        if unknown:
            raise TypeError('Unexpected clustering arguments: {}'.format(
                sorted(unknown)))
        values = np.asarray(to_dense(df.to_numpy() if is_dataframe(df)
                                     else df), dtype=float)
        linkage = _cluster.linkage(values, method=method, metric=metric,
                                   optimal_ordering=optimal_ordering)
        reorder = np.asarray(_cluster.leaves_list(linkage, **args))
        return linkage, reorder

    def hcluster(self, row_cluster=True, col_cluster=True,
                 showRdendrogram=None, showCdendrogram=None, cut_rows=None,
                 cut_cols=None, row_method=None, col_method=None,
                 row_metric=None, col_metric=None, row_groups=None,
                 col_groups=None, row_linkage=None, col_linkage=None, **args):
        """
        Perform hierarchical clustering on the center data.

        Parameters
        ----------
        row_cluster : bool, optional
            Whether to cluster the rows. Defaults to 'True'.
        col_cluster : bool, optional
            Whether to cluster the columns. Defaults to 'True'.
        showRdendrogram : bool, optional
            Whether to show the row dendrogram. Defaults to 'row_cluster'.
        showCdendrogram : bool, optional
            Whether to show the column dendrogram. Defaults to
            'col_cluster'.
        cut_rows, cut_cols : int, optional
            Cut the row / column tree into this many clusters, separated by
            gaps (see :meth:`cut`).
        row_method, col_method, row_metric, col_metric : optional
            'method' / 'metric' of the rows or columns only.
        row_groups, col_groups : str, array or Series, optional
            Cluster within groups: a key of ``dfr`` / ``dfc`` (or of
            ``adata.obs`` / ``adata.var``) or one value per row / column.
            The groups keep their order (that of the categories, missing
            values last), are separated by gaps, and each one gets its own
            tree, stored in ``row_group_linkages`` / ``col_group_linkages``
            as ``{group: (positions, linkage)}``.
        row_linkage, col_linkage : array, optional
            A precomputed linkage matrix (scipy format) of the rows /
            columns, used instead of clustering the data.
        args : optional
            Passed to 'make_dendrogram': method, metric, optimal_ordering,
            count_sort, distance_sort.

        Returns
        -------
        self
        """
        for what, on, cut, groups, linkage in (
                ('row', row_cluster, cut_rows, row_groups, row_linkage),
                ('col', col_cluster, cut_cols, col_groups, col_linkage)):
            given = [n for n, v in (('cut_{}s'.format(what), cut),
                                    ('{}_linkage'.format(what), linkage))
                     if v is not None and v is not False]
            if groups is not None and given:
                raise ValueError('{}_groups cannot be combined with {}.'
                                 .format(what, ' or '.join(given)))
            if not on and (groups is not None or linkage is not None):
                raise ValueError('{0}_groups and {0}_linkage require '
                                 '{0}_cluster=True.'.format(what))
        self._dendro_sort = {k: args[k] for k in ('count_sort',
                                                  'distance_sort')
                             if k in args}
        n_rows, n_cols = self.size
        if row_cluster and n_rows < 2:
            warnings.warn('Cannot cluster a single row.', stacklevel=2)
            row_cluster = False
        if col_cluster and n_cols < 2:
            warnings.warn('Cannot cluster a single column.', stacklevel=2)
            col_cluster = False
        ## Compute everything before changing the state of the object.
        rows = cols = None
        if row_cluster:
            rows = self._cluster_axis(
                self._values, args, row_method, row_metric, row_groups,
                row_linkage, self.row_tracks, self.row_labels, 'obs')
        if col_cluster:
            cols = self._cluster_axis(
                self._values.T, args, col_method, col_metric, col_groups,
                col_linkage, self.col_tracks, self.col_labels, 'var')
        self.showRdendrogram = bool(row_cluster if showRdendrogram is None
                                    else showRdendrogram and row_cluster)
        self.showCdendrogram = bool(col_cluster if showCdendrogram is None
                                    else showCdendrogram and col_cluster)
        ## Cluster-based cuts refer to the previous trees: drop them.
        if self._row_cut and self._row_cut[0] == 'labels':
            self._row_cut, self.row_clusters = None, None
        if self._col_cut and self._col_cut[0] == 'labels':
            self._col_cut, self.col_clusters = None, None
        self.rlinkage, self.rorder, self.row_group_linkages, labels = \
            rows or (None, self._default_rorder, None, None)
        if labels is not None:
            self._row_cut, self.row_clusters = ('labels', labels), labels
        self.clinkage, self.corder, self.col_group_linkages, labels = \
            cols or (None, self._default_corder, None, None)
        if labels is not None:
            self._col_cut, self.col_clusters = ('labels', labels), labels
        if cut_rows is not None or cut_cols is not None:
            self.cut(rows=cut_rows, cols=cut_cols)
        return self

    def _cluster_axis(self, values, args, method, metric, groups, linkage,
                      tracks, labels, ad_attr):
        """Cluster the rows of ``values``; return (linkage, order, trees of
        the groups, group labels 1..k)."""
        args = dict(args)
        if method is not None:
            args['method'] = method
        if metric is not None:
            args['metric'] = metric
        if linkage is not None:
            Z = _cluster._check_tree(linkage, len(values))
            return (Z, np.asarray(_cluster.leaves_list(
                Z, **self._dendro_sort)), None, None)
        if groups is None:
            return self.make_dendrogram(values, **args) + (None, None)
        if isinstance(groups, str):
            track = self._find_track(groups, tracks, labels, ad_attr)
        else:
            what = 'row' if ad_attr == 'obs' else 'column'
            found = as_tracks(groups, labels, True, what)
            if len(found) != 1:
                raise ValueError('The {} groups must be a single key or '
                                 'array.'.format(what))
            track = next(iter(found.values()))
        if track.numeric:
            present = np.unique(track.values[~np.isnan(track.values)])
            members = [(v, track.values == v) for v in present.tolist()]
            missing = np.isnan(track.values)
        else:
            members = [(c, track.codes == track.categories.index(c))
                       for c in track.present_categories()]
            missing = track.codes < 0
        if missing.any():
            members.append((None, missing))
        trees, order = {}, []
        clusters = np.zeros(len(values), dtype=int)
        for i, (name, mask) in enumerate(members):
            pos = np.flatnonzero(mask)
            Z, leaves = self.make_dendrogram(values[pos], **args)
            trees[name] = (pos, Z)
            order.append(pos[leaves])
            clusters[pos] = i + 1
        return None, np.concatenate(order), trees, clusters

    def cut(self, rows=None, cols=None, criterion='maxclust'):
        """
        Split the heatmap into groups separated by gaps.

        Parameters
        ----------
        rows, cols : int, float, str or False, optional
            * int: cut the dendrogram into this many clusters (requires
              :meth:`hcluster` without groups); with ``criterion='distance'``, a float
              height threshold instead.
            * str: a key of ``dfr`` / ``dfc``; a gap is placed wherever its
              value changes along the displayed order (combine with
              ``rorder`` / ``corder`` to sort by it first).
            * False: remove a previous cut.
            * None: leave unchanged.
        criterion : {'maxclust', 'distance'}, optional

        The cluster labels (1..k, numbered from the first displayed group)
        are stored in ``row_clusters`` / ``col_clusters``, aligned with the
        rows / columns of the data.

        Returns
        -------
        self
        """
        if rows is not None:
            self._row_cut, self.row_clusters = self._make_cut(
                rows, criterion, self.rlinkage, self.rorder, self.row_tracks,
                'row')
        if cols is not None:
            self._col_cut, self.col_clusters = self._make_cut(
                cols, criterion, self.clinkage, self.corder, self.col_tracks,
                'column')
        return self

    @staticmethod
    def _make_cut(spec, criterion, linkage, order, tracks, what):
        if spec is False:
            return None, None
        if isinstance(spec, str):
            if spec not in tracks:
                raise KeyError('{!r} is not a key of the {} annotations.'
                               .format(spec, what))
            return ('key', spec), None
        if linkage is None:
            raise RuntimeError('Cutting the {}s into clusters requires '
                               'hierarchical clustering: call hcluster() '
                               'first (without groups).'.format(what))
        labels = _cluster.fcluster(linkage, spec, criterion=criterion,
                                   order=order)
        return ('labels', labels), labels

    def _gaps(self, cut, manual, order, tracks):
        gaps = set(int(g) for g in manual)
        if cut is None:
            return sorted(gaps)
        kind, spec = cut
        if kind == 'labels':
            disp = spec[order]
        else:
            t = tracks[spec].take(order)
            disp = t.codes if t.codes is not None else t.values
        if len(disp) > 1:
            if disp.dtype.kind == 'f':
                same = (disp[1:] == disp[:-1]) | (np.isnan(disp[1:])
                                                  & np.isnan(disp[:-1]))
            else:
                same = disp[1:] == disp[:-1]
            gaps.update((np.flatnonzero(~same) + 1).tolist())
        return sorted(gaps)

    # ------------------------------------------------------------------
    # Generic drawing helpers
    # ------------------------------------------------------------------
    def remove_border(self, ax):
        for side in ('right', 'top', 'left', 'bottom'):
            ax.spines[side].set_visible(False)

    def remove_ticks(self, ax):
        ax.tick_params(axis='both', which='both', bottom=False, top=False,
                       left=False, right=False, labelleft=False,
                       labelbottom=False, labelright=False, labeltop=False)

    def hide_extra_grid(self, ax):
        ax.set_visible(False)

    def _draw_matrix(self, ax, C, cmap, norm, rows, cols, discrete=False,
                     **extra):
        """Draw ``C`` (rows x cols, possibly masked) block by block.

        Uses ``imshow`` (fast, rasterised) when no cell borders are drawn,
        and ``pcolormesh`` otherwise. Cells that may be smaller than a pixel
        are averaged when rendered, so that none of them disappears.
        """
        box, fig = ax.get_position(), ax.figure
        cell = (box.width * fig.get_figwidth() / max(cols.total, 1),
                box.height * fig.get_figheight() / max(rows.total, 1))
        small = min(cell) < _SMALL_CELL
        interpolation = extra.pop('interpolation', None)
        lw = self._linewidths
        mesh = bool(lw) and lw > 0
        artists = []
        for r0, r1 in rows.segments:
            for c0, c1 in cols.segments:
                block = C[r0:r1, c0:c1]
                if mesh:
                    art = ax.pcolormesh(cols.edges(c0, c1), rows.edges(r0, r1),
                                        block, cmap=cmap, norm=norm,
                                        edgecolors=self.edgecolors,
                                        linewidth=lw,
                                        shading='flat', **extra)
                else:
                    x0, y0 = cols.starts[c0], rows.starts[r0]
                    kw = dict(cmap=cmap, norm=norm, aspect='auto',
                              origin='upper',
                              extent=(x0, x0 + (c1 - c0),
                                      y0 + (r1 - r0), y0))
                    kw.update(extra)
                    if interpolation is not None or not small:
                        art = ax.imshow(block, interpolation=interpolation
                                        or 'nearest', **kw)
                    else:
                        art = _imshow_averaged(ax, block, cell, discrete, kw)
                artists.append(art)
        ax.set_xlim(0, cols.total)
        ax.set_ylim(rows.total, 0)
        return artists

    def _style_axes(self, ax):
        ax.grid(False)
        if self.border is False:
            self.remove_border(ax)
        self.remove_ticks(ax)

    # ------------------------------------------------------------------
    # Center heatmap
    # ------------------------------------------------------------------
    def _center_norm(self, values, config):
        finite = values[np.isfinite(values)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        vmin = config.get('vmin', config.get('min', lo))
        vmax = config.get('vmax', config.get('max', hi))
        mid = config.get('vcenter', config.get('mid', None))
        if vmin == vmax:
            vmin, vmax = vmin - 0.5, vmax + 0.5
        if mid is not None:
            if vmin < mid < vmax:
                return MidpointNormalize(vmin=vmin, vmax=vmax, vcenter=mid)
            warnings.warn('The center value {} is outside of ({}, {}) and '
                          'is ignored.'.format(mid, vmin, vmax), stacklevel=3)
        return Normalize(vmin=vmin, vmax=vmax)

    def make_center_plot(self, values, ax, config, cmap=None, rows=None,
                         cols=None, **args):
        C = np.ma.masked_invalid(values)
        norm = self._center_norm(values, config)
        cmap = with_bad(get_cmap(cmap), self.na_color)
        mapper = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mapper.set_array([])
        self.cbar_data['__center__'] = {
            'norm': norm, 'mapper': mapper, 'cmap': cmap, 'values': values,
            'title': config.get('cbar_title', None)}
        rows = rows or _AxisLayout(C.shape[0])
        cols = cols or _AxisLayout(C.shape[1])
        artists = self._draw_matrix(ax, C, cmap, norm, rows, cols, **args)
        ax.grid(False)
        if self.border is False:
            self.remove_border(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        return artists

    # ------------------------------------------------------------------
    # Side plots
    # ------------------------------------------------------------------
    def _kind(self, key):
        return self.track_kinds.get(key, 'heatmap')

    def _iter_tracks(self):
        """Yield (side, key, legend_key) for every side plot, in drawing
        order. ``legend_key`` is unique even if a key is used twice."""
        used = {'__center__'}
        for side, keys in (('left', self.lrows), ('right', self.rrows),
                           ('top', self.tcolumns),
                           ('bottom', self.bcolumns)):
            for key in keys:
                legend_key = key
                if legend_key in used:
                    legend_key = '{} ({})'.format(key, side)
                used.add(legend_key)
                yield side, key, legend_key

    def make_side_plots(self, track, ax, which_side, layout, title=None,
                        legend_key=None, **args):
        """Draw one annotation track on ``ax``.

        ``layout`` is the _AxisLayout of the heatmap dimension that the
        track runs along.
        """
        key = track.name
        legend_key = key if legend_key is None else legend_key
        kind = self._kind(key)
        vertical = which_side in ('left', 'right')
        cmap_spec = self.cmaps.get(key, None)
        if not track.numeric:
            if kind != 'heatmap':
                raise ValueError('Track {!r} is categorical and can only be '
                                 'drawn as a heatmap strip.'.format(key))
            if cmap_spec is None:
                cmap_spec = self.default_cmaps['discrete']
            colors = category_colors(track.categories, cmap_spec)
            cmap = listed_cmap(colors, self.na_color)
            norm = Normalize(vmin=-0.5, vmax=max(len(colors), 1) - 0.5)
            C = np.ma.masked_less(track.codes.astype(float), 0)
            present = track.present_categories()
            index = {c: i for i, c in enumerate(track.categories)}
            labels = [str(c) for c in present]
            cols_ = [colors[index[c]] for c in present]
            if track.has_missing:
                labels.append('NA')
                cols_.append(mpl.colors.to_rgba(self.na_color))
            self.legend_data[legend_key] = {
                'title': key, 'ulab': present, 'labels': labels,
                'colors': cols_, 'cmap': cmap_spec,
                'tdict': {c: index[c] for c in present}}
        else:
            vals = track.values
            finite = vals[np.isfinite(vals)]
            lo = float(finite.min()) if finite.size else 0.0
            hi = float(finite.max()) if finite.size else 1.0
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            norm = Normalize(vmin=lo, vmax=hi)
            if kind != 'heatmap':
                self._draw_panel(track, ax, which_side, layout, kind,
                                 cmap_spec, norm, **args)
                return
            cmap = with_bad(get_cmap(cmap_spec), self.na_color)
            mapper = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
            mapper.set_array([])
            self.cbar_data[legend_key] = {'title': key, 'norm': norm,
                                          'mapper': mapper, 'cmap': cmap,
                                          'values': vals}
            C = np.ma.masked_invalid(vals)
        if vertical:
            self._draw_matrix(ax, C[:, None], cmap, norm, layout,
                              _AxisLayout(1), discrete=not track.numeric,
                              **args)
        else:
            self._draw_matrix(ax, C[None, :], cmap, norm, _AxisLayout(1),
                              layout, discrete=not track.numeric, **args)
        self._style_axes(ax)

    def _draw_panel(self, track, ax, which_side, layout, kind, cmap_spec,
                    norm, **args):
        vertical = which_side in ('left', 'right')
        vals = track.values
        pos = layout.centers
        if cmap_spec is not None and is_cmap_like(cmap_spec):
            color = get_cmap(cmap_spec)(norm(np.nan_to_num(vals)))
        elif cmap_spec is not None and is_color_like(cmap_spec):
            color = cmap_spec
        else:
            color = 'C0'
        if kind == 'bar':
            args.setdefault('linewidth', 0)
            if vertical:
                ax.barh(pos, np.nan_to_num(vals), height=0.8, color=color,
                        **args)
            else:
                ax.bar(pos, np.nan_to_num(vals), width=0.8, color=color,
                       **args)
        elif kind == 'line':
            line_color = color if isinstance(color, str) else 'C0'
            args.setdefault('linewidth', 1)
            for lo, hi in layout.segments:
                p, v = pos[lo:hi], vals[lo:hi]
                if vertical:
                    ax.plot(v, p, color=line_color, **args)
                else:
                    ax.plot(p, v, color=line_color, **args)
        else:
            args.setdefault('s', 6)
            if isinstance(color, str):
                args.setdefault('color', color)
            else:
                args.setdefault('c', color)
            xy = (vals, pos) if vertical else (pos, vals)
            ax.scatter(*xy, **args)
        fs = self._tick_fontsize() * 0.8
        loc = mticker.MaxNLocator(nbins=3, prune='upper')
        if vertical:
            ax.set_ylim(layout.total, 0)
            ax.xaxis.set_major_locator(loc)
            ax.tick_params(axis='x', labelsize=fs, length=2, pad=1)
            ax.tick_params(axis='y', left=False, labelleft=False)
            if which_side == 'left':
                ax.invert_xaxis()
            for s in ('top', 'right' if which_side == 'left' else 'left'):
                ax.spines[s].set_visible(False)
        else:
            ax.set_xlim(0, layout.total)
            ax.yaxis.set_major_locator(loc)
            ax.yaxis.tick_right()
            ax.tick_params(axis='y', labelsize=fs, length=2, pad=1)
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
            for s in ('top', 'left'):
                ax.spines[s].set_visible(False)
        ax.grid(False)
        ax.patch.set_alpha(0)

    # ------------------------------------------------------------------
    # Dendrograms
    # ------------------------------------------------------------------
    def plot_dendrogram(self, linkage, ax, which_side, positions=None,
                        labels=None, **args):
        """
        Draw a dendrogram on ``ax``. ``which_side`` is 'left' or 'top'.
        ``linkage`` is a linkage matrix, or a list of ``(positions,
        linkage)`` drawn side by side (clustering within groups).

        Supported ``args``: color_threshold, above_threshold_color,
        link_color_func, colors (palette), color (default link color) and
        linewidth.

        Returns
        -------
        dict
            Dendrogram coordinates, in the same format as scipy's
            dendrogram output.
        """
        unknown = set(args) - set(_DENDRO_KEYS)
        if unknown:
            warnings.warn('Ignoring unsupported dendrogram arguments {}; '
                          'supported: {}. (Leaf ordering options belong in '
                          'hcluster().)'.format(sorted(unknown),
                                                list(_DENDRO_KEYS)),
                          stacklevel=3)
        threshold = args.get('color_threshold', None)
        link_color_func = args.get('link_color_func', None)
        if threshold is None and link_color_func is None:
            above = args.get('above_threshold_color', args.get('color', 'k'))
        else:
            above = args.get('above_threshold_color', 'C0')
        lw = args.get('linewidth', args.get('linewidths',
                                            mpl.rcParams['lines.linewidth']
                                            * 0.6))
        trees = linkage if isinstance(linkage, list) else \
            [(np.arange(len(linkage) + 1), linkage)]
        n = sum(len(members) for members, _ in trees)
        if threshold == 'default':
            ## the same threshold for all trees
            threshold = 0.7 * max(Z[:, 2].max() if len(Z) else 0.0
                                  for _, Z in trees)
        if positions is None:
            positions = np.arange(n) + 0.5
        d, start = {}, 0
        for members, Z in trees:
            part = _cluster.dendrogram(
                Z, positions=positions[start:start + len(members)],
                color_threshold=threshold, above_threshold_color=above,
                link_color_func=link_color_func,
                colors=args.get('colors', None),
                labels=None if labels is None
                else [labels[i] for i in members], **self._dendro_sort)
            part['leaves'] = [int(members[i]) for i in part['leaves']]
            for key, value in part.items():
                d.setdefault(key, []).extend(value)
            start += len(members)
        ic = np.asarray(d['icoord'], dtype=float).reshape(-1, 4)
        dc = np.asarray(d['dcoord'], dtype=float).reshape(-1, 4)
        if which_side == 'left':
            segs = np.stack([dc, ic], axis=-1)
        else:
            segs = np.stack([ic, dc], axis=-1)
        ax.add_collection(LineCollection(list(segs), colors=d['color_list'],
                                         linewidths=lw))
        tops = dc.max(axis=1) if len(dc) else np.array([1.0])
        hi = float(tops.max()) * 1.05
        lo = float(tops.min()) * 0.95
        if hi <= lo:
            lo, hi = 0.0, max(hi, 1.0)
        span = positions[-1] + 0.5 if len(positions) else 1
        span = max(span, n)
        if which_side == 'top':
            ax.set_xlim(0, span)
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(span, 0)
            ax.set_xlim(hi, lo)
        ax.grid(False)
        self.remove_border(ax)
        ax.patch.set_alpha(0)
        self.remove_ticks(ax)
        return d

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(self, rdendrogram_args=None, cdendrogram_args=None,
            center_args=None, left_args=None, top_args=None, hix=None,
            hiy=None, hix_args=None, hiy_args=None, fn='', save='',
            dpi=500, ax_gap=None, right_args=None, bottom_args=None,
            highlight_rows=None, highlight_cols=None, tight=False):
        """
        Generate the figure. The arguments apply to this figure only; they
        are not remembered by the next call.

        Parameters
        ----------
        rdendrogram_args, cdendrogram_args : dict, optional
            Styling of the row / column dendrogram: color_threshold,
            above_threshold_color, link_color_func, colors, color,
            linewidth.
        center_args : dict, optional
            'min' / 'max' (or 'vmin' / 'vmax') color limits, 'mid' (or
            'vcenter') to center the colormap on a value, and 'cbar_title'.
            Other entries are passed to the drawing function
            (``imshow`` or ``pcolormesh``), e.g. ``{'rasterized': True}``.
            Cells too small for the screen are averaged so that none is
            skipped; ``{'interpolation': 'nearest'}`` disables this.
        left_args, top_args, right_args, bottom_args : dict, optional
            Keyword arguments for the drawing of the side plots.
        highlight_rows, highlight_cols : list, optional
            Row / column labels (or a boolean mask) to highlight with a box.
            The labels of highlighted rows / columns are coloured too.
        hiy, hix : list, optional
            Aliases of ``highlight_rows`` and ``highlight_cols``.
        hiy_args, hix_args : dict, optional
            Properties of the highlight boxes of rows / columns (any
            ``matplotlib.patches.Rectangle`` property, e.g. edgecolor,
            linewidth, facecolor, alpha).
        save, fn : str, optional
            File name to save the figure to.
        dpi : int, optional
            Resolution used when saving. Defaults to 500.
        tight : bool, optional
            Save with ``bbox_inches='tight'``. By default the file has
            exactly the size reported by ``layout['figsize']``.
        ax_gap : float, optional
            Extra space (inches) between the heatmap labels and the
            colorbars / legends.

        Returns
        -------
        fig : matplotlib Figure
        plots : list of lists
            Grid of axes: rows are [column dendrogram], top plots, center,
            bottom plots; columns are [row dendrogram], left plots, center,
            right plots. Cells without a plot are None. ``center_plot`` holds
            the [row, column] index of the heatmap, and ``axes`` gives named
            access to every axes. ``layout`` gives the position and size of
            every element in inches (see :meth:`describe_layout`).
        """
        if fn != '':
            save = fn
        for name, value in (('rdendrogram_args', rdendrogram_args),
                            ('cdendrogram_args', cdendrogram_args),
                            ('center_args', center_args),
                            ('left_args', left_args), ('top_args', top_args),
                            ('right_args', right_args),
                            ('bottom_args', bottom_args)):
            setattr(self, name, dict(value or {}))
        self.ax_gap = 0.0 if ax_gap is None else float(ax_gap)
        highlight_rows = highlight_rows if highlight_rows is not None else hiy
        highlight_cols = highlight_cols if highlight_cols is not None else hix
        self.cbar_data = {}
        self.legend_data = {}
        self.caxs = {}
        self.legends = {}

        rorder, corder, showR, showC, rows, cols, layout = self._prepare()
        if self.linewidths is None:
            cell = min(self.layout['cell_size'])
            big = max(len(rorder), len(corder)) > 100
            self._linewidths = 0 if (big or cell < 0.12) else 1
        else:
            self._linewidths = self.linewidths
        self._row_layout, self._col_layout = rows, cols

        W, H = layout['figsize']
        self.fig = fig = plt.figure(figsize=(W, H))

        def add_axes(rect, label):
            x, y, w, h = rect
            return fig.add_axes([x / W, y / H, w / W, h / H], label=label)

        self.axes = axes = {'left': {}, 'right': {}, 'top': {},
                            'bottom': {}}
        center = axes['center'] = add_axes(layout['heatmap'], 'center')
        values = self._values[np.ix_(rorder, corder)]
        center_cfg = {k: v for k, v in self.center_args.items()
                      if k in _CENTER_KEYS}
        center_extra = {k: v for k, v in self.center_args.items()
                        if k not in _CENTER_KEYS}
        self.make_center_plot(values, center, center_cfg,
                              cmap=self.default_cmaps['center'], rows=rows,
                              cols=cols, **center_extra)

        side_args = {'left': self.left_args, 'right': self.right_args,
                     'top': self.top_args, 'bottom': self.bottom_args}
        for side, key, legend_key in self._iter_tracks():
            if side in ('left', 'right'):
                track, lay = self.row_tracks[key].take(rorder), rows
            else:
                track, lay = self.col_tracks[key].take(corder), cols
            ax = add_axes(layout[side][key], '{}:{}'.format(side, key))
            axes[side][key] = ax
            self.make_side_plots(track, ax, side, lay, legend_key=legend_key,
                                 **dict(side_args[side]))
            self._track_title(ax, side, key, layout)

        if showR:
            ax = axes['row_dendrogram'] = add_axes(layout['row_dendrogram'],
                                                   'row_dendrogram')
            self.rdendrogram = self.plot_dendrogram(
                self._trees('row'), ax, 'left', positions=rows.centers,
                labels=self.row_labels, **self.rdendrogram_args)
        if showC:
            ax = axes['col_dendrogram'] = add_axes(layout['col_dendrogram'],
                                                   'col_dendrogram')
            self.cdendrogram = self.plot_dendrogram(
                self._trees('col'), ax, 'top', positions=cols.centers,
                labels=self.col_labels, **self.cdendrogram_args)

        xlab_ax = axes['bottom'][self.bcolumns[-1]] if self.bcolumns \
            else center
        ylab_ax = axes['right'][self.rrows[-1]] if self.rrows else center
        self._set_tick_labels(xlab_ax, ylab_ax, rorder, corder, rows, cols)

        if highlight_rows is not None:
            self._highlight(highlight_rows, hiy_args, rorder, rows, cols,
                            self.row_labels, center, ylab_ax, 'row')
        if highlight_cols is not None:
            self._highlight(highlight_cols, hix_args, corder, cols, rows,
                            self.col_labels, center, xlab_ax, 'column')

        if self.show_cbar:
            self._draw_legends(layout)

        self.plots, self.center_plot = self._plot_grid(showR, showC)
        if save != '':
            ## 'standard' overrides a 'tight' savefig.bbox in rcParams
            with mpl.rc_context({'savefig.bbox': 'tight' if tight
                                 else 'standard'}):
                self.fig.savefig(save, dpi=dpi)
        return self.fig, self.plots

    # ------------------------------------------------------------------
    # Labels, titles and highlights
    # ------------------------------------------------------------------
    def _tick_fontsize(self):
        from matplotlib.font_manager import FontProperties
        size = self.tick_size
        if size is None:
            size = mpl.rcParams['ytick.labelsize']
        return FontProperties(size=size).get_size_in_points() * self._s

    def _title_fs(self):
        from matplotlib.font_manager import FontProperties
        size = FontProperties(size=self.sub_title_font_size)
        return size.get_size_in_points() * self._s

    def _srot(self, key):
        """Rotation of a left / right track title: horizontal when it fits
        within the track, vertical otherwise (unless ``srot`` is set)."""
        if self.side_plot_label_rot is not None:
            return self.side_plot_label_rot
        width = text_extent([key], self._title_fs())[0]
        return 0 if width <= self._track_thickness(key) else 90

    def _track_title(self, ax, side, key, layout=None):
        fs = self._title_fs()
        if side in ('left', 'right'):
            rot = self._srot(key)
            if rot:
                # centered across the track, starting just above it (text
                # rotated clockwise ends there instead)
                down = np.sin(np.deg2rad(rot)) < 0
                ax.text(0.5, 1.0, str(key) + ' ' if down else ' ' + str(key),
                        transform=ax.transAxes, rotation=rot,
                        ha='right' if down else 'left',
                        va='center_baseline', fontsize=fs,
                        rotation_mode='anchor')
            else:
                ax.text(0.5, 1.0, str(key), transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=fs)
        else:
            pad = 0.08 * self._s
            if side == 'top' and layout:
                # keep clear of the titles of the right-hand plots
                pad += layout['_right_block']
            if self._kind(key) != 'heatmap':
                pad += self._panel_tick_width()
            trans = mpl.transforms.offset_copy(ax.transAxes, fig=ax.figure,
                                               x=pad * 72, y=0,
                                               units='points')
            ax.text(1.0, 0.5, str(key), transform=trans, ha='left',
                    va='center_baseline', fontsize=fs,
                    rotation_mode='anchor')

    def _set_tick_labels(self, xax, yax, rorder, corder, rows, cols):
        fs = self._tick_fontsize()
        if self.showxticks:
            rot = self.xrot or 0
            if rot % 180 == 0:
                ha, va = 'center', 'top'
            else:
                ha, va = 'right', 'center' if rot % 90 == 0 else 'top'
            xax.set_xticks(cols.centers)
            xax.set_xticklabels([str(x) for x in self.col_labels[corder]],
                                rotation=rot, fontsize=fs, ha=ha, va=va,
                                rotation_mode='anchor')
            xax.tick_params(axis='x', which='both', length=0,
                            labelbottom=True)
        if self.showyticks:
            yax.yaxis.tick_right()
            yax.set_yticks(rows.centers)
            yax.set_yticklabels([str(y) for y in self.row_labels[rorder]],
                                rotation=self.yrot, fontsize=fs, va='center')
            yax.tick_params(axis='y', which='both', length=0,
                            labelright=True, labelleft=False)

    def _highlight(self, which, style, order, along, across, labels, ax,
                   label_ax, what):
        which = np.asarray(which)
        if which.ndim == 0:
            which = which.reshape(1)
        pos = resolve_order(which, labels, 'highlight_{}s'.format(what))
        display = np.full(len(labels), -1, dtype=np.intp)
        display[order] = np.arange(len(order))
        disp = np.unique(display[pos])
        if (disp < 0).any():
            warnings.warn('Some highlighted {}s are not displayed.'.format(
                what), stacklevel=3)
        disp = disp[disp >= 0]
        props = {'fill': False, 'edgecolor': 'red', 'linewidth': 1.5,
                 'zorder': 5, 'clip_on': False}
        props.update(style or {})
        if 'color' in props and 'edgecolor' not in (style or {}):
            props['edgecolor'] = props.pop('color')
        gapset = set(along.gaps)
        runs = []
        for d in disp:
            if runs and d == runs[-1][1] + 1 and d not in gapset:
                runs[-1][1] = d
            else:
                runs.append([d, d])
        for a, b in runs:
            lo, length = along.starts[a], along.starts[b] + 1 - along.starts[a]
            if what == 'row':
                rect = Rectangle((0, lo), across.total, length, **props)
            else:
                rect = Rectangle((lo, 0), length, across.total, **props)
            ax.add_patch(rect)
        color = props.get('edgecolor', 'red')
        show = self.showyticks if what == 'row' else self.showxticks
        if show and color not in (None, 'none'):
            ticks = (label_ax.get_yticklabels() if what == 'row'
                     else label_ax.get_xticklabels())
            for d in disp:
                if d < len(ticks):
                    ticks[d].set_color(color)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _track_thickness(self, key):
        """Thickness (inches) of the side plot ``key``."""
        if self._kind(key) == 'heatmap':
            spec, default = self.track_size, _DEFAULT_SIZES['track']
        else:
            spec, default = self.panel_size, _DEFAULT_SIZES['panel']
        if isinstance(spec, dict):
            value = spec.get(key, default)
        else:
            value = default if spec is None else spec
        return value * self._s

    def _panel_tick_width(self):
        return (text_extent(['-0.00'], self._tick_fontsize() * 0.8)[0]
                + 0.05 * self._s)

    def _legend_items(self):
        """Describe the colorbars and legends (before they are drawn)."""
        def frange(v, cfg=None):
            v = v[np.isfinite(v)]
            lo = float(v.min()) if v.size else 0.0
            hi = float(v.max()) if v.size else 1.0
            cfg = cfg or {}
            lo = cfg.get('vmin', cfg.get('min', lo))
            hi = cfg.get('vmax', cfg.get('max', hi))
            return float(lo), float(hi)

        items = [{'type': 'cbar', 'key': '__center__',
                  'title': self.center_args.get('cbar_title', None),
                  'range': frange(self._values, self.center_args)}]
        for side, key, legend_key in self._iter_tracks():
            t = (self.row_tracks if side in ('left', 'right')
                 else self.col_tracks)[key]
            if t.numeric and self._kind(key) != 'heatmap':
                continue
            if t.numeric:
                items.append({'type': 'cbar', 'key': legend_key,
                              'title': key, 'range': frange(t.values)})
            else:
                labels = [str(c) for c in t.present_categories()]
                if t.has_missing:
                    labels.append('NA')
                items.append({'type': 'legend', 'key': legend_key,
                              'title': key, 'labels': labels})
        # Colorbars first, then legends (stable within each group).
        return ([it for it in items if it['type'] == 'cbar']
                + [it for it in items if it['type'] == 'legend'])

    def _legend_flow(self, avail_h):
        """Place the colorbars and legends in columns of height at most
        ``avail_h`` (or the tallest single item). Returns the total width,
        the total height and the items with their offsets (inches)."""
        s = self._s
        fs = self._title_fs()
        line = fs / 72.0
        tick_fs = self._tick_fontsize()
        items = self._legend_items()
        cb_w, cb_h = self.colorbar_size[0] * s, self.colorbar_size[1] * s
        gap = 0.18 * s
        entry_h = 1.5 * line
        for it in items:
            title = it.get('title')
            tw, th = text_extent([title], fs) if title else (0.0, 0.0)
            it['tw'] = tw
            if it['type'] == 'cbar':
                lo, hi = it['range']
                top = max(abs(lo), abs(hi))
                if top >= 1e4 or 0 < top < 1e-2:
                    ticks = ['-0.0x10-00']
                else:
                    ticks = ['{:.3g}'.format(v) for v in
                             (lo, hi, 0.5 * (lo + hi))]
                lw = text_extent(ticks, tick_fs)[0] + 0.12 * s
                it['w'] = max(cb_w + lw, tw)
                it['h'] = (th + 0.08 * s if title else 0.0) + cb_h
                it['cb'] = (cb_w, cb_h)
        # Columns are as tall as the heatmap block, or as the tallest
        # colorbar / the shortest possible legend if that is taller.
        floor = [it['h'] for it in items if it['type'] == 'cbar']
        if any(it['type'] == 'legend' for it in items):
            floor.append(2.0 * line + entry_h)
        avail_h = max([avail_h] + floor)
        for it in items:
            if it['type'] != 'legend':
                continue
            lab_w = text_extent(it['labels'], fs)[0] if it['labels'] else 0
            n = max(len(it['labels']), 1)
            rows_fit = max(1, int((avail_h - 2 * line) // entry_h))
            ncol = int(np.ceil(n / rows_fit))
            nrow = int(np.ceil(n / ncol))
            it['ncol'] = ncol
            col_w = 1.5 * line + lab_w
            it['w'] = max(ncol * col_w + (ncol - 1) * line,
                          it['tw']) + 0.4 * line
            it['h'] = 1.6 * line + nrow * entry_h + 0.4 * line
        columns, cur, used = [], [], 0.0
        prev_type = None
        height = 0.0
        for it in items:
            new_col = cur and (used + it['h'] > avail_h + 1e-9 or
                               it['type'] != prev_type)
            if new_col:
                columns.append(cur)
                cur, used = [], 0.0
            it['y'] = used
            cur.append(it)
            height = max(height, used + it['h'])
            used += it['h'] + gap
            prev_type = it['type']
        if cur:
            columns.append(cur)
        x = 0.0
        for col in columns:
            w = max(it['w'] for it in col)
            for it in col:
                it['x'] = x
            x += w + gap
        width = x - gap if columns else 0.0
        return width, height, items

    def _compute_layout(self, rorder, corder, showR, showC, n_row_gaps,
                        n_col_gaps, target=None, fill=False, warn=True):
        """Compute the position (inches) of every panel.

        Every element has a fixed size; the heatmap too unless ``fill`` is
        set, in which case each dimension of the heatmap left free by
        ``heatmap_size`` / ``cell_size`` fills ``target`` (the figure
        size). Without a ``target`` the figure is sized to its contents;
        with one, the contents are centered in it and the figure is
        enlarged (with a warning) if they do not fit.
        """
        s = self._s
        margin = self.margin * s
        sx, sy = self.spacing[0] * s, self.spacing[1] * s
        fs = self._title_fs()
        tick_fs = self._tick_fontsize()
        pad = 0.06 * s
        thick = self._track_thickness

        rd_w = (self.dendrogram_size[0] * self.rdendrogram_size * s
                if showR else 0.0)
        cd_h = (self.dendrogram_size[1] * self.cdendrogram_size * s
                if showC else 0.0)
        left_w = [thick(k) for k in self.lrows]
        right_w = [thick(k) for k in self.rrows]
        top_h = [thick(k) for k in self.tcolumns]
        bottom_h = [thick(k) for k in self.bcolumns]

        # Space needed by labels.
        lr_keys = list(self.lrows) + list(self.rrows)
        title_h = max([text_extent([k], fs, rotation=self._srot(k))[1] + pad
                       for k in lr_keys] or [0.0])
        tb_keys = list(self.tcolumns) + list(self.bcolumns)
        tb_title_w = 0.0
        for k in tb_keys:
            w = text_extent([k], fs)[0] + 0.1 * s
            if self._kind(k) != 'heatmap':
                w += self._panel_tick_width()
            tb_title_w = max(tb_title_w, w)
        ylab_w = 0.0
        if self.showyticks:
            ylab_w = text_extent(self.row_labels[rorder], tick_fs,
                                 rotation=self.yrot)[0] + 0.08 * s
        xlab_h = xlab_over = 0.0
        if self.showxticks:
            xw, xh = text_extent(self.col_labels[corder], tick_fs,
                                 rotation=self.xrot)
            xlab_h = xh + 0.08 * s
            # rotated labels hang to the left of their column
            xlab_over = xw if (self.xrot or 0) % 90 else 0.5 * xw
        if any(self._kind(k) != 'heatmap' for k in lr_keys):
            xlab_h = max(xlab_h, 1.6 * tick_fs / 72.0)
        right_space = max(ylab_w, tb_title_w)

        def block(sizes, extra, spacing):
            total = sum(sizes) + spacing * len(sizes)
            if extra:
                total += extra + spacing
            return total

        left_block = block(left_w, rd_w, sx)
        left_pad = max(0.0, xlab_over - left_block)
        # titles wider than their track (``srot``) may stick out on the left
        x = rd_w + sx if rd_w else 0.0
        for k, w in zip(self.lrows, left_w):
            rot = self._srot(k)
            title_w = text_extent([k], fs, rotation=rot)[0]
            if rot % 180 == 0:
                title_w *= 0.5
            elif np.sin(np.deg2rad(2 * rot)) > 0:
                title_w = 0.0  # leans to the right
            left_pad = max(left_pad, title_w - x - 0.5 * w)
            x += w + sx
        right_block = sum(right_w) + sx * len(right_w)
        top_block = block(top_h, cd_h, sy)
        bottom_block = sum(bottom_h) + sy * len(bottom_h)
        top_extra = max(0.0, title_h - top_block)
        fixed_w = left_pad + left_block + right_block + right_space
        fixed_h = top_block + top_extra + bottom_block + xlab_h

        squeezed = []

        def center_len(i, n, n_gaps, avail):
            hs, cs = self.heatmap_size, self.cell_size
            if hs is not None and hs[i] is not None:
                return hs[i] * s
            if cs is not None and cs[i] is not None:
                return (n * cs[i] + n_gaps * self.gap_size) * s
            if avail is None:
                return _DEFAULT_SIZES['heatmap'] * s
            if avail < _MIN_HEATMAP:
                squeezed.append(avail)
                return _MIN_HEATMAP
            return avail

        # Heights first: the legends wrap at the height of the heatmap
        # block, and their width is then known for the horizontal layout.
        center_h = center_len(1, len(rorder), n_row_gaps,
                              target[1] - 2 * margin - fixed_h
                              if fill else None)
        content_h = fixed_h + center_h
        legend_w, legend_h, legend_items = 0.0, 0.0, []
        if self.show_cbar:
            legend_w, legend_h, legend_items = self._legend_flow(content_h)
            legend_w += (0.15 + self.ax_gap) * s
        center_w = center_len(0, len(corder), n_col_gaps,
                              target[0] - 2 * margin - fixed_w - legend_w
                              if fill else None)
        content_w = fixed_w + center_w + legend_w
        inner_h = max(content_h, legend_h)
        need_w, need_h = content_w + 2 * margin, inner_h + 2 * margin
        if target is None:
            W, H = need_w, need_h
        else:
            W, H = target
            if need_w > W + 1e-6 or need_h > H + 1e-6:
                if warn:
                    warnings.warn(
                        'The figure size ({:.2f}, {:.2f}) is too small for '
                        'the requested elements, which need ({:.2f}, {:.2f}) '
                        'inches{}; the figure was enlarged. Leave figsize '
                        'out to size the figure to its contents, or use '
                        "fit='scale'.".format(
                            W, H, need_w, need_h,
                            ' (with a heatmap of at least {} inch)'.format(
                                _MIN_HEATMAP) if squeezed else ''),
                        stacklevel=5)
                W, H = max(W, need_w), max(H, need_h)
        ox, oy = 0.5 * (W - need_w), 0.5 * (H - need_h)

        # Gaps in data units so that they measure ``gap_size`` inches.
        def gap_units(n, n_gaps, length):
            if not n_gaps:
                return 0.0
            g = min(self.gap_size * s, 0.5 * length / n_gaps)
            return g * n / max(length - n_gaps * g, 1e-6)

        top = oy + margin + inner_h
        cx = ox + margin + left_pad + left_block
        cy = top - content_h + xlab_h + bottom_block
        out = {'figsize': (W, H), 'scale': s,
               'heatmap': (cx, cy, center_w, center_h),
               'row_dendrogram': None, 'col_dendrogram': None,
               'left': {}, 'right': {}, 'top': {}, 'bottom': {},
               'colorbars': {}, 'legends': {},
               '_row_gap': gap_units(len(rorder), n_row_gaps, center_h),
               '_col_gap': gap_units(len(corder), n_col_gaps, center_w),
               '_right_block': right_block}
        x = ox + margin + left_pad
        if showR:
            out['row_dendrogram'] = (x, cy, rd_w, center_h)
            x += rd_w + sx
        for k, w in zip(self.lrows, left_w):
            out['left'][k] = (x, cy, w, center_h)
            x += w + sx
        x = cx + center_w + sx
        for k, w in zip(self.rrows, right_w):
            out['right'][k] = (x, cy, w, center_h)
            x += w + sx
        y = cy + center_h + sy
        for k, h in zip(self.tcolumns[::-1], top_h[::-1]):
            out['top'][k] = (cx, y, center_w, h)
            y += h + sy
        if showC:
            out['col_dendrogram'] = (cx, y, center_w, cd_h)
        y = cy - sy
        for k, h in zip(self.bcolumns, bottom_h):
            y -= h
            out['bottom'][k] = (cx, y, center_w, h)
            y -= sy
        lx = cx + center_w + right_block + right_space + (0.15 +
                                                           self.ax_gap) * s
        for it in legend_items:
            x, y = lx + it['x'], top - it['y'] - it['h']
            if it['type'] == 'cbar':
                out['colorbars'][it['key']] = (x, y) + it['cb']
            else:
                out['legends'][it['key']] = (x, y, it['w'], it['h'])
        out['_legend_items'] = legend_items
        return out

    def _layout_for(self, rorder, corder, showR, showC, n_row_gaps,
                    n_col_gaps):
        """Resolve the scale factor (``fit='scale'``) and the layout."""
        args = (rorder, corder, showR, showC, n_row_gaps, n_col_gaps)
        self._s = 1.0
        if self.fit != 'scale':
            return self._compute_layout(*args, target=self.figsize,
                                        fill=self.figsize is not None)
        W, H = self.figsize
        for _ in range(12):
            nw, nh = self._compute_layout(*args, warn=False)['figsize']
            r = min(W / nw, H / nh)
            if 1.0 <= r < 1.002:
                break
            self._s *= r
        return self._compute_layout(*args, target=self.figsize)

    def _trees(self, which):
        """The linkage of an axis, the list of (positions, linkage) of its
        groups, or None."""
        groups = (self.row_group_linkages if which == 'row'
                  else self.col_group_linkages)
        if groups is not None:
            return list(groups.values())
        return self.rlinkage if which == 'row' else self.clinkage

    def _prepare(self):
        """Display orders, gaps and layout of the next figure."""
        rorder = np.asarray(self.rorder, dtype=np.intp)
        corder = np.asarray(self.corder, dtype=np.intp)
        showR = self.showRdendrogram and self._trees('row') is not None and \
            len(rorder) == self.size[0]
        showC = self.showCdendrogram and self._trees('col') is not None and \
            len(corder) == self.size[1]
        row_gaps = self._gaps(self._row_cut, self.gaps_row, rorder,
                              self.row_tracks)
        col_gaps = self._gaps(self._col_cut, self.gaps_col, corder,
                              self.col_tracks)
        layout = self._layout_for(rorder, corder, showR, showC,
                                  len(row_gaps), len(col_gaps))
        rows = _AxisLayout(len(rorder), row_gaps, layout['_row_gap'])
        cols = _AxisLayout(len(corder), col_gaps, layout['_col_gap'])
        cw, ch = layout['heatmap'][2:]
        layout['cell_size'] = (cw / max(cols.total, 1),
                               ch / max(rows.total, 1))
        self.layout = {k: v for k, v in layout.items()
                       if not k.startswith('_')}
        return rorder, corder, showR, showC, rows, cols, layout

    def describe_layout(self):
        """
        Return a table of the size and position of every element of the
        figure, in inches from the bottom-left corner, as :meth:`run` would
        draw it with the current settings (also stored in ``layout``).
        """
        if not hasattr(self, 'ax_gap'):
            self.ax_gap = 0.0
        layout = self._prepare()[-1]
        rows = [('heatmap', layout['heatmap']),
                ('row_dendrogram', layout['row_dendrogram']),
                ('col_dendrogram', layout['col_dendrogram'])]
        for side in ('left', 'right', 'top', 'bottom'):
            rows += [('{}: {}'.format(side, k), r)
                     for k, r in layout[side].items()]
        rows += [('colorbar: {}'.format('heatmap' if k == '__center__'
                                        else k), r)
                 for k, r in layout['colorbars'].items()]
        rows += [('legend: {}'.format(k), r)
                 for k, r in layout['legends'].items()]
        rows = [(n, r) for n, r in rows if r is not None]
        width = max(len(n) for n, _ in rows)
        W, H = layout['figsize']
        out = ['figure: {:.3f} x {:.3f} in (scale {:.3g})'.format(
                   W, H, layout['scale']),
               'cell: {:.3f} x {:.3f} in'.format(*layout['cell_size']),
               '{:<{w}}  {:>7}  {:>7}  {:>7}  {:>7}'.format(
                   'element', 'x', 'y', 'width', 'height', w=width)]
        for name, r in rows:
            out.append('{:<{w}}  {:7.3f}  {:7.3f}  {:7.3f}  {:7.3f}'.format(
                name, *r, w=width))
        return '\n'.join(out)

    # ------------------------------------------------------------------
    # Colorbars and legends
    # ------------------------------------------------------------------
    def _cbar_formatter(self, norm):
        top = max(abs(float(norm.vmin)), abs(float(norm.vmax)))
        if top >= 1e4 or (0 < top < 1e-2):
            return MathTextSciFormatter("%1.1e")
        return mticker.ScalarFormatter(useOffset=False)

    def plot_cbar(self, stored, ax, discrete, key, fmt=None, **kwargs):
        """
        Draw a colorbar on ``ax`` (continuous values) or a legend
        (``discrete=True``, the legend is anchored to the axes).
        """
        fs = self._title_fs()
        if discrete:
            handles = [Patch(facecolor=c, edgecolor='none')
                       for c in stored['colors']]
            kw = dict(loc='upper left', bbox_to_anchor=(0, 1), frameon=False,
                      title=stored.get('title', key), fontsize=fs,
                      title_fontsize=fs, borderaxespad=0, borderpad=0.2,
                      labelspacing=0.3, handlelength=1.0, handleheight=1.0,
                      handletextpad=0.5, columnspacing=1.0)
            kw.update(kwargs)
            try:
                leg = ax.legend(handles, stored['labels'], alignment='left',
                                **kw)
            except TypeError:  # matplotlib < 3.6
                leg = ax.legend(handles, stored['labels'], **kw)
                leg._legend_box.align = 'left'
            ax.axis('off')
            return leg
        cb = self.fig.colorbar(stored['mapper'], cax=ax,
                               format=fmt or self._cbar_formatter(
                                   stored['norm']))
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=self._tick_fontsize(), length=2)
        title = stored.get('title', None)
        if title is not None:
            ax.text(0, 1, str(title), transform=mpl.transforms.offset_copy(
                ax.transAxes, fig=self.fig, y=0.08 * 72 * self._s,
                units='points'),
                ha='left', va='bottom', fontsize=fs)
        return cb

    def _draw_legends(self, layout):
        fig = self.fig
        W, H = layout['figsize']
        fs = self._title_fs()
        for it in layout['_legend_items']:
            key = it['key']
            if it['type'] == 'cbar':
                stored = self.cbar_data.get(key)
                if stored is None:
                    continue
                x, y, cb_w, cb_h = layout['colorbars'][key]
                cax = fig.add_axes([x / W, y / H, cb_w / W, cb_h / H],
                                   label='cbar:{}'.format(key))
                self.caxs[key] = cax
                self.plot_cbar(stored, cax, discrete=False, key=key)
            else:
                stored = self.legend_data.get(key)
                if stored is None:
                    continue
                x, y, _, h = layout['legends'][key]
                y_top = y + h
                handles = [Patch(facecolor=c, edgecolor='none')
                           for c in stored['colors']]
                kw = dict(loc='upper left', bbox_to_anchor=(x / W, y_top / H),
                          bbox_transform=fig.transFigure, frameon=False,
                          title=stored['title'], fontsize=fs,
                          title_fontsize=fs, ncol=it['ncol'], borderaxespad=0,
                          borderpad=0.2, labelspacing=0.3, handlelength=1.0,
                          handleheight=1.0, handletextpad=0.5,
                          columnspacing=1.0)
                try:
                    leg = fig.legend(handles, stored['labels'],
                                     alignment='left', **kw)
                except TypeError:  # matplotlib < 3.6
                    leg = fig.legend(handles, stored['labels'], **kw)
                    leg._legend_box.align = 'left'
                self.legends[key] = leg

    def _plot_grid(self, showR, showC):
        axes = self.axes
        row_spec = ((['cdend'] if showC else [])
                    + [('top', k) for k in self.tcolumns] + ['center']
                    + [('bottom', k) for k in self.bcolumns])
        col_spec = ((['rdend'] if showR else [])
                    + [('left', k) for k in self.lrows] + ['center']
                    + [('right', k) for k in self.rrows])
        ci, cj = row_spec.index('center'), col_spec.index('center')
        grid = [[None] * len(col_spec) for _ in row_spec]
        grid[ci][cj] = axes['center']
        for i, r in enumerate(row_spec):
            if r == 'cdend':
                grid[i][cj] = axes['col_dendrogram']
            elif r != 'center':
                grid[i][cj] = axes[r[0]][r[1]]
        for j, c in enumerate(col_spec):
            if c == 'rdend':
                grid[ci][j] = axes['row_dendrogram']
            elif c != 'center':
                grid[ci][j] = axes[c[0]][c[1]]
        return grid, [ci, cj]


# --------------------------------------------------------------------------
# Size helpers
# --------------------------------------------------------------------------
_DEFAULT_SIZES = {'heatmap': 4.0, 'track': 0.2, 'panel': 0.8,
                  'dendrogram': 0.8, 'colorbar': (0.15, 1.0),
                  'spacing': 0.04}
_MIN_HEATMAP = 0.3


def _nonneg(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise TypeError('{} must be a number of inches.'.format(name))
    if not np.isfinite(value) or value < 0:
        raise ValueError('{} must be a non-negative number of inches.'
                         .format(name))
    return value


def _pair(value, name, none_ok=True):
    """A size given as one number or a pair -> (a, b); entries may be None
    when ``none_ok``."""
    if np.ndim(value) == 0 and value is not None:
        value = (value, value)
    try:
        a, b = value
    except (TypeError, ValueError):
        raise TypeError('{} must be a number or a pair of numbers.'
                        .format(name))
    out = []
    for v in (a, b):
        if v is None and none_ok:
            out.append(None)
        else:
            out.append(_nonneg(v, name))
    if name in ('figsize', 'colorbar_size', 'heatmap_size', 'cell_size') \
            and any(v == 0 for v in out):
        raise ValueError('{} must be positive.'.format(name))
    return tuple(out)


def _size_spec(value, name):
    """track_size / panel_size: None, a number, or a dict key -> inches."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {k: _nonneg(v, name) for k, v in value.items()}
    return _nonneg(value, name)


# --------------------------------------------------------------------------
# AnnData helpers (duck-typed, anndata is never imported)
# --------------------------------------------------------------------------
def _as_key_list(keys):
    if keys is None:
        return []
    if isinstance(keys, str):
        return [keys]
    return list(keys)


def _anndata_parts(adata, layer=None, use_raw=False, var_names=None):
    if use_raw and layer is not None:
        raise ValueError('Use either layer or use_raw, not both.')
    if use_raw:
        if adata.raw is None:
            raise ValueError('adata.raw is not set.')
        X, var, all_vars = adata.raw.X, adata.raw.var, adata.raw.var_names
    elif layer is not None:
        X, var, all_vars = adata.layers[layer], adata.var, adata.var_names
    else:
        X, var, all_vars = adata.X, adata.var, adata.var_names
    all_vars = np.asarray(all_vars)
    if var_names is not None:
        if isinstance(var_names, str):
            var_names = [var_names]
        lookup = {v: i for i, v in enumerate(all_vars.tolist())}
        missing = [v for v in var_names if v not in lookup]
        if missing:
            raise KeyError('Variables not found in the AnnData object: '
                           '{}'.format(missing[:10]))
        names, counts = np.unique(all_vars.astype(str), return_counts=True)
        repeated = set(names[counts > 1].tolist())
        repeated = [v for v in var_names if str(v) in repeated]
        if repeated:
            raise ValueError('Variable names {} are not unique in the AnnData '
                             'object; call adata.var_names_make_unique() '
                             'first.'.format(repeated[:10]))
        idx = np.array([lookup[v] for v in var_names], dtype=np.intp)
        # files opened in backed mode need increasing indices
        columns, order = np.unique(idx, return_inverse=True)
        X = np.asarray(to_dense(X[:, columns]))[:, order]
        var = var.iloc[idx]
        all_vars = all_vars[idx]
    values = np.asarray(to_dense(X), dtype=float)
    return values, np.asarray(adata.obs_names), all_vars, adata.obs, var


def _anndata_meta(frame, spec, what):
    """Resolve dfr / dfc given as keys of adata.obs / adata.var."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return frame
    if isinstance(spec, str) or (isinstance(spec, (list, tuple)) and
                                 all(isinstance(k, str) for k in spec)):
        keys = _as_key_list(spec)
        missing = [k for k in keys if k not in frame.columns]
        if missing:
            raise KeyError('Keys {} not found in adata.{}.'.format(missing,
                                                                   what))
        return frame[keys]
    return spec
