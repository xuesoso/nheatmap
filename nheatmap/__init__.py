name = "nheatmap"
__version__ = "0.2.0"

from .plot import nheatmap, MidpointNormalize, MathTextSciFormatter
from . import cluster, scripts

nhm = nheatmap
nhm.__version__ = __version__

__all__ = ['nhm', 'nheatmap', 'cluster', 'scripts', 'MidpointNormalize',
           'MathTextSciFormatter', '__version__']
