"""Figure style and output helpers shared by the paper plotting scripts."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import cmap

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
})

# ParaView "fast" colormap, as a Matplotlib colormap.
FAST_CMAP = cmap.Colormap("paraview:fast").to_matplotlib()


def save_figure(fig, stem):
    """Write PDF and PNG (300 dpi) next to each other and close the figure."""
    for extension in ("pdf", "png"):
        fig.savefig(f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def add_zero_contour(ax, triang, values, color="k", linewidth=0.7):
    """Draw the zero level set of a nodal field where it changes sign."""
    values = np.asarray(values, dtype=float)
    if np.min(values) < 0.0 < np.max(values):
        ax.tricontour(triang, values, levels=[0.0], colors=color,
                      linewidths=linewidth, zorder=4)
