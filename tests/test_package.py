"""Package metadata and the plotting helpers."""

import matplotlib.pyplot as plt

import warriorcaste
from warriorcaste import plotting


def test_version():
    assert warriorcaste.__version__ == "1.0.0"


def test_style_and_bc_labels():
    plotting.use_style()
    assert plt.rcParams["lines.linewidth"] == 2.0
    assert plotting.bc(-480) == "480 BC"
    assert plotting.bc(14) == "AD 14"
