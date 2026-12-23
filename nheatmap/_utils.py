"""
Input normalisation and small helpers.

pandas and anndata are optional: objects are recognised by duck typing, so
neither package is imported here.
"""
import copy
import re
import warnings
from collections.abc import Mapping

import numpy as np
import matplotlib as mpl
from matplotlib.colors import Colormap, ListedColormap, is_color_like, \
    to_rgba

DEFAULT_LABELSIZE = 'medium'


# --------------------------------------------------------------------------
# Duck typing
# --------------------------------------------------------------------------
def is_dataframe(x):
    return (hasattr(x, 'columns') and hasattr(x, 'index')
            and hasattr(x, 'iloc'))


def is_series(x):
    return (hasattr(x, 'index') and hasattr(x, 'iloc')
            and not hasattr(x, 'columns'))


def is_anndata(x):
    return all(hasattr(x, a) for a in ('X', 'obs', 'var', 'obs_names',
                                       'var_names'))


def to_dense(x):
    """Convert scipy sparse matrices (or anything with ``toarray``) and the
    on-disk matrices of backed AnnData objects."""
    if hasattr(x, 'to_memory') and not hasattr(x, 'toarray'):
        x = x.to_memory()
    if hasattr(x, 'toarray'):
        return x.toarray()
    return x


def is_missing(x):
    if x is None:
        return True
    if isinstance(x, (float, np.floating)):
        return x != x
    name = type(x).__name__
    return name in ('NAType', 'NaTType')


# --------------------------------------------------------------------------
# Matrix input
# --------------------------------------------------------------------------
def as_matrix(data, row_labels=None, col_labels=None):
    """
    Return ``(values, row_labels, col_labels, labeled)`` from a DataFrame,
    a 2-D array-like or a sparse matrix.

    ``labeled`` is a pair of booleans (rows, columns), True when the labels
    were explicitly provided (by the user or by the DataFrame), i.e. when
    they can be used to align metadata.
    """
    row_labeled = col_labeled = False
    if is_dataframe(data):
        try:
            values = np.asarray(data.to_numpy(dtype=float))
        except (TypeError, ValueError):
            bad = [c for c in data.columns
                   if getattr(data[c].dtype, 'kind', 'O') not in 'iufb']
            raise TypeError('The data must be numeric; non-numeric columns: '
                            '{}'.format(bad[:10]))
        rl, cl = np.asarray(data.index), np.asarray(data.columns)
        row_labeled = col_labeled = True
    else:
        values = np.asarray(to_dense(data), dtype=float)
        rl = cl = None
    if values.ndim != 2:
        raise ValueError('The data must be 2-dimensional, got shape '
                         '{}.'.format(values.shape))
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError('The data is empty (shape {}).'.format(values.shape))
    if row_labels is not None:
        rl = np.asarray(row_labels)
        row_labeled = True
    if col_labels is not None:
        cl = np.asarray(col_labels)
        col_labeled = True
    if rl is None:
        rl = np.arange(values.shape[0])
    if cl is None:
        cl = np.arange(values.shape[1])
    if len(rl) != values.shape[0] or len(cl) != values.shape[1]:
        raise ValueError('The number of row / column labels does not match '
                         'the data shape {}.'.format(values.shape))
    return values, rl, cl, (row_labeled, col_labeled)


def scale_values(values, how):
    """Z-score the rows or columns of ``values`` (as pheatmap's ``scale``)."""
    if how is None or how is False or how == 'none':
        return values
    if how in ('row', 'rows'):
        axis = 1
    elif how in ('column', 'columns', 'col'):
        axis = 0
    else:
        raise ValueError("scale must be None, 'row' or 'column'.")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(values, axis=axis, keepdims=True)
        std = np.nanstd(values, axis=axis, ddof=1, keepdims=True)
    std = np.where((std > 0) & np.isfinite(std), std, 1.0)
    return (values - mean) / std


# --------------------------------------------------------------------------
# Metadata (side tracks)
# --------------------------------------------------------------------------
class Track:
    """
    One annotation track (a column of ``dfr`` / ``dfc``), aligned with the
    rows / columns of the data.

    Attributes
    ----------
    name : hashable
    values : numpy.ndarray
        float array for numerical tracks, object array otherwise.
    numeric : bool
    categories : list or None
        Ordered categories for categorical tracks.
    codes : numpy.ndarray or None
        Category index per entry, -1 for missing values.
    """

    def __init__(self, name, values, categories=None):
        self.name = name
        values = np.asarray(values)
        if values.ndim != 1:
            values = values.reshape(-1)
        if categories is None and values.dtype.kind == 'O':
            values = _numbers(values)
        kind = values.dtype.kind
        self.numeric = categories is None and kind in 'iuf'
        if self.numeric:
            self.values = values.astype(float)
            self.categories = None
            self.codes = None
        else:
            self.values = values.astype(object)
            self.categories, self.codes = _encode(self.values, categories)

    def take(self, order):
        t = copy.copy(self)
        t.values = self.values[order]
        if self.codes is not None:
            t.codes = self.codes[order]
        return t

    def present_categories(self):
        if self.codes is None:
            return []
        used = np.unique(self.codes[self.codes >= 0])
        return [self.categories[i] for i in used]

    @property
    def has_missing(self):
        if self.numeric:
            return bool(np.isnan(self.values).any())
        return bool((self.codes < 0).any())


def _numbers(values):
    """Convert an object array of numbers (and missing values) to float;
    other arrays are returned unchanged."""
    missing = np.array([is_missing(v) for v in values], dtype=bool)
    present = values[~missing]
    if not len(present) or not all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool) for v in present):
        return values
    out = np.full(len(values), np.nan)
    out[~missing] = present.astype(float)
    return out


def natural_key(x):
    """Sort key that orders '2' before '10' and mixed types by string."""
    s = str(x)
    parts = re.split(r'(\d+)', s)
    return tuple((0, int(p), '') if p.isdigit() else (1, 0, p)
                 for p in parts if p != '')


def _encode(values, categories=None):
    missing = np.array([is_missing(v) for v in values], dtype=bool)
    if categories is None:
        uniq = {}
        for v in values[~missing]:
            uniq.setdefault(v, None)
        uniq = list(uniq)
        try:
            if all(isinstance(u, (bool, np.bool_)) for u in uniq) or \
                    all(isinstance(u, (int, float, np.number)) for u in uniq):
                categories = sorted(uniq)
            else:
                categories = sorted(uniq, key=natural_key)
        except TypeError:
            categories = sorted(uniq, key=natural_key)
    else:
        categories = list(categories)
    lookup = {c: i for i, c in enumerate(categories)}
    codes = np.full(len(values), -1, dtype=np.intp)
    for i, v in enumerate(values):
        if not missing[i]:
            try:
                codes[i] = lookup[v]
            except KeyError:
                raise ValueError('Value {!r} is not one of the categories '
                                 '{}.'.format(v, categories))
    return categories, codes


def _series_to_track(name, s):
    """Build a Track from a pandas Series (duck-typed)."""
    cat = getattr(s, 'cat', None)
    if cat is not None:
        return Track(name, np.asarray(s.to_numpy(), dtype=object),
                     categories=list(cat.categories))
    kind = getattr(s.dtype, 'kind', 'O')
    if kind in 'iuf':
        try:
            return Track(name, s.to_numpy(dtype=float, na_value=np.nan))
        except TypeError:  # very old pandas
            return Track(name, np.asarray(s, dtype=float))
    return Track(name, np.asarray(s.to_numpy(), dtype=object))


def _array_to_track(name, values):
    values = np.asarray(values)
    if values.dtype.kind == 'b':
        values = values.astype(object)
    return Track(name, values)


def _is_default_index(labels):
    """True for 0..n-1, i.e. labels that carry no information."""
    return all(isinstance(v, (int, np.integer)) and v == i
               for i, v in enumerate(labels))


def _align_positions(meta_labels, target_labels, labeled, n, what):
    """
    Return positions into the metadata that align it with the data, or None
    when both are already in the same order.

    Labels are never ignored silently: a partial or ambiguous match is an
    error, and unrelated labels give a warning before aligning by position.
    """
    if meta_labels is None:
        return None
    meta, target = list(meta_labels), list(target_labels)
    if labeled and meta != target:
        lookup, repeated = {}, set()
        for i, lab in enumerate(meta):
            if lab in lookup:
                repeated.add(lab)
            else:
                lookup[lab] = i
        missing = [t for t in target if t not in lookup]
        hint = (' To align by position instead, pass the annotations as a '
                'dict of arrays.')
        if not missing:
            ambiguous = [t for t in target if t in repeated]
            if ambiguous:
                raise ValueError(
                    'The {} metadata has several entries for the labels {}, '
                    'so it cannot be aligned with the data.{}'.format(
                        what, ambiguous[:5], hint))
            return np.array([lookup[t] for t in target], dtype=np.intp)
        if len(missing) < len(target):
            raise ValueError(
                'The {} metadata has no entry for {} of the {} data labels, '
                'e.g. {}.{}'.format(what, len(missing), n, missing[:5], hint))
        if len(meta) == n and not (_is_default_index(meta)
                                   or _is_default_index(target)):
            warnings.warn(
                'The labels of the {} metadata (e.g. {!r}) do not match those '
                'of the data (e.g. {!r}); aligning by position.'.format(
                    what, meta[0], target[0]), stacklevel=4)
    if len(meta) != n:
        raise ValueError('The {} metadata has {} entries but the data has {}, '
                         'and its index does not contain the data '
                         'labels.'.format(what, len(meta), n))
    return None


def as_tracks(meta, target_labels, labeled, what):
    """
    Normalise side-plot metadata to an ordered ``{name: Track}`` dict whose
    tracks are aligned with ``target_labels``.

    ``meta`` may be a DataFrame, a Series, a mapping of name -> 1-D values,
    or a 1-D array (named 'annotation').
    """
    if meta is None:
        return {}
    n = len(target_labels)
    tracks = {}
    if is_dataframe(meta):
        pos = _align_positions(np.asarray(meta.index), target_labels,
                               labeled, n, what)
        for col in meta.columns:
            if col in tracks:
                raise ValueError('Duplicate column {!r} in the {} metadata.'
                                 .format(col, what))
            s = meta[col]
            if is_dataframe(s):
                raise ValueError('Duplicate column {!r} in the {} metadata.'
                                 .format(col, what))
            tracks[col] = _series_to_track(col, s)
    elif is_series(meta):
        pos = _align_positions(np.asarray(meta.index), target_labels,
                               labeled, n, what)
        name = meta.name if meta.name is not None else 'annotation'
        tracks[name] = _series_to_track(name, meta)
    elif isinstance(meta, Mapping):
        pos = None
        for name, vals in meta.items():
            if is_series(vals):
                p = _align_positions(np.asarray(vals.index), target_labels,
                                     labeled, n, what)
                t = _series_to_track(name, vals)
                tracks[name] = t.take(p) if p is not None else t
            else:
                tracks[name] = _array_to_track(name, vals)
            if len(tracks[name].values) != n:
                raise ValueError('Track {!r} of the {} metadata has {} entries '
                                 'but the data has {}.'.format(
                                     name, what, len(tracks[name].values), n))
    else:
        arr = np.asarray(meta)
        if arr.ndim != 1:
            raise TypeError('The {} metadata must be a DataFrame, a Series, a '
                            'dict of 1-D arrays or a 1-D array.'.format(what))
        pos = _align_positions(None, target_labels, labeled, n, what)
        if len(arr) != n:
            raise ValueError('The {} metadata has {} entries but the data has '
                             '{}.'.format(what, len(arr), n))
        tracks['annotation'] = _array_to_track('annotation', arr)
    if pos is not None:
        tracks = {k: t.take(pos) for k, t in tracks.items()}
    return tracks


def resolve_order(order, labels, what):
    """Convert an order given as positions or labels to positions."""
    order = np.asarray(order)
    n = len(labels)
    if order.ndim != 1:
        raise ValueError('{} must be 1-dimensional.'.format(what))
    if order.dtype.kind in 'iu' and labels.dtype.kind not in 'iu':
        pos = order.astype(np.intp)
    elif order.dtype.kind == 'b':
        if len(order) != n:
            raise ValueError('Boolean {} must have length {}.'.format(what, n))
        return np.flatnonzero(order)
    else:
        lookup = {lab: i for i, lab in enumerate(labels.tolist())}
        try:
            pos = np.array([lookup[v] for v in order.tolist()], dtype=np.intp)
        except KeyError as e:
            if order.dtype.kind in 'iu':
                pos = order.astype(np.intp)
            else:
                raise KeyError('{} contains an unknown label {}.'.format(
                    what, e))
    if pos.size and (pos.min() < -n or pos.max() >= n):
        raise IndexError('{} contains out-of-range positions.'.format(what))
    return pos % n if pos.size else pos


def sort_order(track, ascending=True):
    """Stable ordering of the entries of a Track."""
    if track.numeric:
        key = track.values.copy()
        nan = np.isnan(key)
        key[nan] = np.inf if ascending else -np.inf
    else:
        key = track.codes.astype(float)
        key[key < 0] = np.inf if ascending else -np.inf
    if ascending:
        return np.argsort(key, kind='stable')
    return np.argsort(-key, kind='stable')


# --------------------------------------------------------------------------
# Colours
# --------------------------------------------------------------------------
def get_cmap(cmap=None):
    """Return a fresh copy of a colormap given by name or object."""
    if isinstance(cmap, Colormap):
        return copy.copy(cmap)
    if cmap is None:
        cmap = mpl.rcParams['image.cmap']
    registry = getattr(mpl, 'colormaps', None)
    if registry is not None:
        return copy.copy(registry[cmap])
    return copy.copy(mpl.cm.get_cmap(cmap))  # matplotlib < 3.5


def is_cmap_like(x):
    if isinstance(x, Colormap):
        return True
    if isinstance(x, str):
        try:
            get_cmap(x)
            return True
        except (KeyError, ValueError):
            return False
    return False


def category_colors(categories, cmap):
    """
    Return one RGBA colour per category.

    ``cmap`` may be a dict ``{category: color}``, a list of colours, a
    colormap name or a Colormap. Named colormaps are sampled evenly across
    their range.
    """
    k = len(categories)
    if isinstance(cmap, Mapping):
        colors, missing = [], []
        for c in categories:
            if c in cmap:
                colors.append(to_rgba(cmap[c]))
            elif str(c) in cmap:
                colors.append(to_rgba(cmap[str(c)]))
            else:
                missing.append(c)
        if missing:
            raise ValueError('The colour dictionary has no entry for {}.'
                             .format(missing))
        return colors
    if isinstance(cmap, (list, tuple)) and not is_cmap_like(cmap) and \
            all(is_color_like(c) for c in cmap):
        if not cmap:
            raise ValueError('The colour list is empty.')
        return [to_rgba(cmap[i % len(cmap)]) for i in range(k)]
    cm = get_cmap(cmap)
    if k <= 1:
        return [cm(0.0)] * k
    return [cm(i / (k - 1)) for i in range(k)]


def with_bad(cmap, color):
    """Return a copy of ``cmap`` drawing masked values with ``color``."""
    if hasattr(cmap, 'with_extremes'):  # matplotlib >= 3.4
        return cmap.with_extremes(bad=color)
    cmap = copy.copy(cmap)
    cmap.set_bad(color)
    return cmap


def listed_cmap(colors, na_color):
    return with_bad(ListedColormap(colors if colors else [na_color]),
                    na_color)


# --------------------------------------------------------------------------
# Text measurement (in inches), used to size the layout
# --------------------------------------------------------------------------
_TTP = None


def text_extent(texts, fontsize=None, rotation=0, sample=8):
    """
    Return the largest (width, height) in inches over ``texts`` rendered at
    ``fontsize`` and rotated by ``rotation`` degrees.
    """
    global _TTP
    from matplotlib.font_manager import FontProperties
    texts = [str(t) for t in texts]
    if not texts:
        return 0.0, 0.0
    if fontsize is None:
        fontsize = mpl.rcParams['font.size']
    prop = FontProperties(size=fontsize)
    size_pt = prop.get_size_in_points()
    longest = sorted(set(texts), key=len, reverse=True)[:sample]
    w = h = 0.0
    try:
        if _TTP is None:
            from matplotlib.textpath import TextToPath
            _TTP = TextToPath()
        for s in longest:
            tw, th, td = _TTP.get_text_width_height_descent(s, prop,
                                                             ismath=False)
            w, h = max(w, tw), max(h, th + td)
    except Exception:  # pragma: no cover - font problems
        w = max(len(s) for s in longest) * 0.6 * size_pt
        h = 1.2 * size_pt
    h = max(h, size_pt)
    w, h = w / 72.0, h / 72.0
    if rotation:
        r = np.deg2rad(rotation % 180)
        w, h = (abs(w * np.cos(r)) + abs(h * np.sin(r)),
                abs(w * np.sin(r)) + abs(h * np.cos(r)))
    return w, h
