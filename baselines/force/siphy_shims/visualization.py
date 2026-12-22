"""Shim for SiPhy's release: external/sam2/plot/visualize.py imports `visualization.make_legend`, which the repo does
not ship; the function lives in plot/plot_utils.py. Put this folder on PYTHONPATH."""
from plot.plot_utils import make_legend  # noqa: F401
