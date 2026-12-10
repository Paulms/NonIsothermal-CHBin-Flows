"""Field snapshots and arrest curves of the structure benchmark (paper Section 5.1).

Reads the quiescent run C0 and the transport run C3 from results/structure and
writes:
  fig_fields.{pdf,png}    fig:fields, 5 by 4 snapshots of C3
  fig_arrest.{pdf,png}    fig:arrest, maximal speed and yielded area fraction of C0 and C3

The speed and yielded area fraction quoted in the text are also printed.

Usage:
  python plots/plot_fields.py --results results --out figures
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

from style import FAST_CMAP, add_zero_contour, save_figure
import matplotlib.pyplot as plt
from vtu import (cell_yielded, fluid_fractions, max_velocity, read_series,
                 record_at, run_paths, triangulation)

FIELD_TIMES = (0.02, 0.05, 0.11, 0.50)
SUMMARY_TIMES = (0.0, 0.02, 0.05, 0.10, 0.11, 0.50)
THETA_C = 1250.0
# Fixed range of theta/theta_c: the two plateaus of the initial datum,
# which the scheme keeps over the run.
THETA_RANGE = (0.96, 1.04)


def _unit_axes(ax):
    """Unit square with equal aspect, as in every snapshot panel."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")


def _compact_colorbar(fig, mappable, ax, ticks, fmt):
    """Narrow colorbar with small tick labels, as used in every row."""
    colorbar = fig.colorbar(mappable, ax=ax, fraction=0.045, pad=0.018,
                            aspect=22, ticks=ticks)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
    colorbar.ax.tick_params(labelsize=6, pad=1, length=2)
    colorbar.outline.set_linewidth(0.4)
    for tick in colorbar.ax.yaxis.get_major_ticks():
        tick.label1.set_clip_on(False)


def make_fields_figure(c3_records, output_stem):
    """Snapshots at four times: phase, temperature, speed, rigid zone, pressure."""
    fig, axes = plt.subplots(5, 4, figsize=(6.3, 6.45),
                             sharex=True, sharey=True,
                             constrained_layout=True)
    rigid_cmap = ListedColormap(["black", "white"])
    rigid_norm = BoundaryNorm([-0.5, 0.5, 1.5], rigid_cmap.N)
    for column, time in enumerate(FIELD_TIMES):
        record = record_at(c3_records, time)
        triang = triangulation(record)
        phi = np.asarray(record["fields"]["phi"], dtype=float)
        speed = np.linalg.norm(
            np.asarray(record["fields"]["u"], dtype=float), axis=1)
        pressure = np.asarray(record["fields"]["p"], dtype=float)
        theta = np.asarray(record["fields"]["theta"], dtype=float) / THETA_C

        # Row 0: phase field.
        ax = axes[0, column]
        _unit_axes(ax)
        img = ax.tricontourf(triang, np.clip(phi, -1.0, 1.0),
                             levels=np.linspace(-1.0, 1.0, 31),
                             cmap=FAST_CMAP,
                             norm=Normalize(vmin=-1.0, vmax=1.0),
                             extend="neither")
        add_zero_contour(ax, triang, phi, color="k", linewidth=0.8)
        _compact_colorbar(fig, img, ax, [-1.0, 0.0, 1.0], "%.2g")
        if column == 0:
            ax.set_ylabel(r"$\phi$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)
        ax.set_title(rf"$t={time:.2f}$")

        # Row 1: temperature on one fixed scale for every column.
        ax = axes[1, column]
        _unit_axes(ax)
        # The nodal values overshoot the range by the nonlinear tolerance;
        # the levels are padded by a hair so the outer level is filled.
        theta_levels = np.linspace(THETA_RANGE[0] - 1.0e-6,
                                   THETA_RANGE[1] + 1.0e-6, 31)
        img = ax.tricontourf(triang, np.clip(theta, *THETA_RANGE),
                             levels=theta_levels, cmap="inferno",
                             norm=Normalize(*THETA_RANGE))
        add_zero_contour(ax, triang, phi, color="w", linewidth=0.6)
        _compact_colorbar(fig, img, ax,
                          [THETA_RANGE[0], 1.0, THETA_RANGE[1]], "%.2f")
        if column == 0:
            ax.set_ylabel(r"$\theta_h/\theta_c$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)

        # Row 2: velocity magnitude.
        ax = axes[2, column]
        _unit_axes(ax)
        vmax = max_velocity(record)
        if vmax == 0.0:
            vmax = 1.0
        img = ax.tricontourf(triang, speed,
                             levels=np.linspace(0.0, vmax, 31),
                             cmap="viridis",
                             norm=Normalize(vmin=0.0, vmax=vmax))
        _compact_colorbar(fig, img, ax, [0.0, vmax / 2.0, vmax], "%.2g")
        if column == 0:
            ax.set_ylabel(r"$|u_h|$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)

        # Row 3: rigid zone (black), yielded zone (white).
        ax = axes[3, column]
        _unit_axes(ax)
        ax.tripcolor(triang, facecolors=cell_yielded(record).astype(float),
                     shading="flat", cmap=rigid_cmap, norm=rigid_norm,
                     edgecolors="none")
        add_zero_contour(ax, triang, phi, color="black", linewidth=0.8)
        if column == 0:
            handles = (
                Patch(facecolor="white", edgecolor="black", label="flowing"),
                Patch(facecolor="black", edgecolor="black", label="rigid"),
            )
            ax.legend(handles=handles, frameon=False, loc="lower left",
                      fontsize=6.5, handlelength=0.7, handleheight=0.7,
                      handletextpad=0.3, borderpad=0.2, labelspacing=0.2)
            ax.set_ylabel("rigid zone")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)

        # Row 4: pressure, symmetric scale chosen per column because its
        # range falls by a factor of four across the row.
        ax = axes[4, column]
        _unit_axes(ax)
        p_span = float(np.max(np.abs(pressure)))
        img = ax.tricontourf(triang, pressure,
                             levels=np.linspace(-p_span, p_span, 31),
                             cmap=FAST_CMAP,
                             norm=Normalize(vmin=-p_span, vmax=p_span),
                             extend="both")
        _compact_colorbar(fig, img, ax, [-p_span, 0.0, p_span], "%.2g")
        if column == 0:
            ax.set_ylabel(r"$p$")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$x$")

    # Filled contours are rasterized to keep the file small; the zero
    # level sets and the axes stay vector.
    for ax in axes.ravel():
        for artist in ax.collections:
            artist.set_rasterized(True)
    save_figure(fig, output_stem)


def make_arrest_figure(c0_records, c3_records, output_stem):
    """Maximal speed (log scale) and yielded area fraction of C0 and C3."""
    fig, (ax_speed, ax_area) = plt.subplots(
        1, 2, figsize=(6.3, 2.65), constrained_layout=True)
    series = (
        (c0_records, "quiescent", "C1", "--"),
        (c3_records, "transport", "C0", "-"),
    )
    positive_speeds = []
    for records, label, color, linestyle in series:
        times = np.asarray([record["time"] for record in records])
        speeds = np.asarray([max_velocity(record) for record in records])
        area_fractions = np.asarray(
            [fluid_fractions(record)[0] for record in records])
        positive = speeds > 0.0
        ax_speed.plot(times, np.where(positive, speeds, np.nan),
                      color=color, linestyle=linestyle, label=label)
        ax_area.plot(times, area_fractions, color=color,
                     linestyle=linestyle, label=label)
        positive_speeds.extend(speeds[positive])
    ax_speed.set_yscale("log")
    ax_speed.set_ylim(min(positive_speeds) / 2.0,
                      max(positive_speeds) * 2.0)
    ax_speed.set_xlabel(r"$t$")
    ax_speed.set_ylabel(r"$\max |u_h|$")
    ax_speed.set_xlim(0.0, 0.5)
    ax_speed.legend(frameon=False, loc="best")
    ax_area.set_xlabel(r"$t$")
    ax_area.set_ylabel("fluid area fraction")
    ax_area.set_xlim(0.0, 0.5)
    ax_area.set_ylim(0.0, 1.05)
    ax_area.legend(frameon=False, loc="best")
    save_figure(fig, output_stem)


def print_summary(c0_records, c3_records):
    """Print the maximal speed and yielded area fraction at the quoted times."""
    print("run   t      max|u|       yielded area fraction")
    for label, records in (("C0", c0_records), ("C3", c3_records)):
        for time in SUMMARY_TIMES:
            record = record_at(records, time)
            print(f"{label:<4}  {time:0.2f}   {max_velocity(record):0.3e}"
                  f"   {fluid_fractions(record)[0]:0.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results",
                        help="results root (default: results)")
    parser.add_argument("--out", default="figures",
                        help="output directory (default: figures)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c0_records = read_series(run_paths(args.results, "structure", "C0")[0])
    c3_records = read_series(run_paths(args.results, "structure", "C3")[0])

    make_fields_figure(c3_records, out / "fig_fields")
    make_arrest_figure(c0_records, c3_records, out / "fig_arrest")
    print_summary(c0_records, c3_records)


if __name__ == "__main__":
    main()
