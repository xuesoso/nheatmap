import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_import_does_not_pull_optional_packages():
    code = ("import sys; sys.path.insert(0, {!r}); import matplotlib; "
            "matplotlib.use('Agg'); import nheatmap, numpy as np; "
            "g = nheatmap.nhm(np.random.rand(8, 5), dfr={{'a': list('aabbccdd')}}); "
            "g.hcluster(optimal_ordering=True, cut_rows=2); g.run(); "
            "bad = [m for m in ('pandas', 'scipy', 'anndata', 'sklearn') "
            "if m in sys.modules]; print(bad); assert not bad, bad"
            ).format(ROOT)
    res = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True)
    assert res.returncode == 0, res.stderr + res.stdout


def test_version():
    import nheatmap
    assert nheatmap.__version__ == nheatmap.nhm.__version__ == '0.2.0'
