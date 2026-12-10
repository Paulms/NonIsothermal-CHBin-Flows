"""Thermally triggered yielding figures of the paper (Section 5.2).

Reads the heated run H1w and the unheated reference H0 from results/thermal and
writes:
  fig_thermal_fields.{pdf,png}     fig:thermal-fields, snapshots of H1w
  fig_thermal_history.{pdf,png}    fig:thermal-history, speed and yielded area of H1w and H0

The heat window and the critical temperature are read from the H1w metadata.
The control run Hcw is not shown here; its metrics are in thermal_metrics.py.

Usage:
  python plots/plot_thermal.py --results results --out figures
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from style import FAST_CMAP, add_zero_contour, save_figure
import matplotlib.pyplot as plt
from vtu import (cell_yielded, fluid_fractions, max_velocity, read_metadata,
                 read_series, record_at, run_paths, triangulation)

FIELD_TIMES = (0.25, 0.50, 1.25)
THETA_RATIO_LIMITS = (1.0, 1.55)
# Isotherm theta = (1 + ln(4)/4) theta_c, where the heated threshold equals
# the threshold of the structure benchmark at theta_c.
ISOTHERM_LEVEL = 1.0 + np.log(4.0) / 4.0


def read_settings(results):
    """Heat window (t0, t1) and critical temperature from the H1w metadata."""
    _, metadata_path = run_paths(results, "thermal", "H1w")
    metadata = read_metadata(metadata_path)
    case = metadata["case"]
    heat_window = (float(case["heat_t0"]), float(case["heat_t1"]))
    return heat_window, float(metadata["params"]["theta_c"])


def _configure_axis(ax, row, column):
    """Unit-square layout; tick labels only on the outer panels."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks((0.0, 0.5, 1.0))
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.tick_params(
        left=column == 0,
        labelleft=column == 0,
        bottom=row == 2,
        labelbottom=row == 2,
    )


def _scientific_mathtext(value):
    """Compact scientific notation, without math delimiters."""
    if value == 0.0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def _format_speed_tick(value, _position):
    """Speed colorbar tick label in scientific mathtext."""
    return rf"${_scientific_mathtext(value)}$"


def _format_colorbar(colorbar, ticks):
    """Compact colorbar formatting, as in the other field figure."""
    colorbar.set_ticks(ticks)
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(_format_speed_tick))
    colorbar.ax.tick_params(labelsize=6, pad=1, length=2)
    colorbar.outline.set_linewidth(0.4)
    for tick in colorbar.ax.yaxis.get_major_ticks():
        tick.label1.set_clip_on(False)


def fig_thermal_fields(records, output_stem, theta_c):
    """3 by 3 snapshots: temperature, rigid zone with isotherm, speed."""
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(6.3, 6.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    rigid_cmap = ListedColormap(["black", "white"])
    rigid_norm = BoundaryNorm([-0.5, 0.5, 1.5], rigid_cmap.N)
    theta_norm = Normalize(vmin=THETA_RATIO_LIMITS[0],
                           vmax=THETA_RATIO_LIMITS[1])
    theta_levels = np.linspace(THETA_RATIO_LIMITS[0],
                               THETA_RATIO_LIMITS[1], 31)
    theta_mappable = None

    for column, time in enumerate(FIELD_TIMES):
        record = record_at(records, time)
        triang = triangulation(record)
        phi = np.asarray(record["fields"]["phi"], dtype=float)
        theta_ratio = (np.asarray(record["fields"]["theta"], dtype=float)
                       / float(theta_c))

        ax_theta = axes[0, column]
        _configure_axis(ax_theta, 0, column)
        theta_mappable = ax_theta.tricontourf(
            triang,
            theta_ratio,
            levels=theta_levels,
            cmap=FAST_CMAP,
            norm=theta_norm,
            extend="both",
        )
        add_zero_contour(ax_theta, triang, phi, color="k", linewidth=0.8)
        if column == 0:
            ax_theta.set_ylabel(r"$\theta_h/\theta_c$")
        ax_theta.set_title(rf"$t={time:.2f}$")

        ax_rigid = axes[1, column]
        _configure_axis(ax_rigid, 1, column)
        ax_rigid.tripcolor(
            triang,
            facecolors=cell_yielded(record).astype(float),
            shading="flat",
            cmap=rigid_cmap,
            norm=rigid_norm,
            edgecolors="none",
        )
        add_zero_contour(ax_rigid, triang, phi, color="0.55", linewidth=1.0)
        ax_rigid.tricontour(
            triang,
            theta_ratio,
            levels=[ISOTHERM_LEVEL],
            colors="C3",
            linestyles="--",
            linewidths=0.8,
            zorder=5,
        )
        if column == 0:
            ax_rigid.set_ylabel("rigid zone")

        ax_speed = axes[2, column]
        _configure_axis(ax_speed, 2, column)
        speed = np.linalg.norm(
            np.asarray(record["fields"]["u"], dtype=float), axis=1)
        speed_max = max_velocity(record)
        vmax = speed_max if speed_max != 0.0 else 1.0
        speed_mappable = ax_speed.tricontourf(
            triang,
            speed,
            levels=np.linspace(0.0, vmax, 31),
            cmap="viridis",
            norm=Normalize(vmin=0.0, vmax=vmax),
        )
        ax_speed.text(
            0.025,
            0.975,
            rf"$\max |u_h| = {_scientific_mathtext(speed_max)}$",
            transform=ax_speed.transAxes,
            ha="left",
            va="top",
            color="white",
            fontsize=6,
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none",
                  "boxstyle": "round,pad=0.18"},
            zorder=6,
        )
        speed_colorbar = fig.colorbar(
            speed_mappable,
            ax=ax_speed,
            fraction=0.045,
            pad=0.018,
            aspect=22,
            ticks=[0.0, vmax / 2.0, vmax],
        )
        _format_colorbar(speed_colorbar, [0.0, vmax / 2.0, vmax])
        if column == 0:
            ax_speed.set_ylabel(r"$|u_h|$")
        ax_speed.set_xlabel(r"$x$")

    theta_colorbar = fig.colorbar(
        theta_mappable,
        ax=axes[0, :],
        orientation="horizontal",
        fraction=0.08,
        pad=0.08,
        aspect=35,
        ticks=list(THETA_RATIO_LIMITS),
    )
    theta_colorbar.set_label(r"$\theta_h/\theta_c$")
    theta_colorbar.ax.tick_params(labelsize=7, length=2)
    theta_colorbar.outline.set_linewidth(0.4)

    row_legend_handles = (
        Patch(facecolor="black", edgecolor="black", label="rigid"),
        Patch(facecolor="white", edgecolor="black", label="yielded"),
        Line2D([0], [0], color="C3", linestyle="--", linewidth=0.8,
               label=r"$\theta = (1 + \ln 4 / 4)\theta_c$"),
    )
    fig.legend(
        handles=row_legend_handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.315),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=0.9,
        handleheight=0.7,
        handletextpad=0.35,
        columnspacing=1.1,
        borderpad=0.2,
    )

    for ax in axes.ravel():
        for artist in ax.collections:
            artist.set_rasterized(True)
    save_figure(fig, output_stem)


def fig_thermal_history(series, output_stem, heat_window):
    """Maximal speed (log scale) and yielded area fraction of H1w and H0."""
    fig, (ax_speed, ax_area) = plt.subplots(
        1, 2, figsize=(6.3, 2.65), constrained_layout=True)
    heat_t0, heat_t1 = heat_window
    for ax in (ax_speed, ax_area):
        ax.axvspan(heat_t0, heat_t1, color="0.9", zorder=0)

    curves = (
        ("H1w", "heated", "C0", "-"),
        ("H0", "unheated", "0.45", ":"),
    )
    positive_speeds = []
    for key, label, color, linestyle in curves:
        records = series[key]
        times = np.asarray([record["time"] for record in records])
        speeds = np.asarray([max_velocity(record) for record in records])
        positive = speeds > 0.0
        ax_speed.plot(times, np.where(positive, speeds, np.nan),
                      color=color, linestyle=linestyle, label=label)
        area_fractions = np.asarray(
            [fluid_fractions(record)[0] for record in records])
        ax_area.plot(times, area_fractions, color=color,
                     linestyle=linestyle, label=label)
        positive_speeds.extend(speeds[positive])

    if not positive_speeds:
        raise ValueError("History data contain no positive velocity")
    ax_speed.set_yscale("log")
    ax_speed.set_ylim(min(positive_speeds) / 2.0,
                      max(positive_speeds) * 2.0)
    ax_speed.set_xlabel(r"$t$")
    ax_speed.set_ylabel(r"$\max |u_h|$")
    ax_speed.set_xlim(0.0, 1.25)

    ax_area.set_xlabel(r"$t$")
    ax_area.set_ylabel("fluid area fraction")
    ax_area.set_xlim(0.0, 1.25)
    ax_area.set_ylim(0.0, 1.05)
    ax_area.legend(frameon=False, loc="upper right")

    save_figure(fig, output_stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results",
                        help="results root (default: results)")
    parser.add_argument("--out", default="figures",
                        help="output directory (default: figures)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    heat_window, theta_c = read_settings(args.results)
    series = {
        label: read_series(run_paths(args.results, "thermal", label)[0])
        for label in ("H1w", "H0")
    }
    fig_thermal_fields(series["H1w"], out / "fig_thermal_fields", theta_c)
    fig_thermal_history(series, out / "fig_thermal_history", heat_window)


if __name__ == "__main__":
    main()
