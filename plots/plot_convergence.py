"""Self-convergence figures and tables of the paper (Section 5, tab:eoc-*).

Reads results/convergence/errors_{temporal,spatial}_t<instant>.csv (errors
against the reference, with observed rates) and diffs_*.csv (successive
differences, reference-free rates). Writes:
  fig_eoc_temporal.{pdf,png}   fig:eoc, left panel: error against dt
  fig_eoc_spatial.{pdf,png}    fig:eoc, right panel: error against h=1/nx
  table_eoc.tex                errors and observed rates of both studies at one instant
  table_eoc_instants.tex       reference-free rates at the three instants (tab:eoc-instants)

The mu curve is dashed. In the temporal study it is marked supplementary,
because its discrete value lives at a half step and levels with different
dt are compared at slightly different instants.

Usage:
  python plots/plot_convergence.py --results results --out figures --instant 0.0500
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

from style import save_figure
import matplotlib.pyplot as plt

INSTANTS = ("0.0250", "0.0500", "0.2500")
INSTANT_LABELS = {
    "0.0250": r"t=0.025",
    "0.0500": r"t^{*}=0.05",
    "0.2500": r"t=T",
}
ERROR_FIELDS = ("phi_L2", "phi_H1", "u_L2", "u_H1", "theta_L2", "mu_L2")

FIELDS = [
    ("phi_L2", r"$\|\phi-\phi_{\mathrm{ref}}\|_{L^2}$", "C0", "o"),
    ("phi_H1", r"$\|\phi-\phi_{\mathrm{ref}}\|_{H^1}$", "C1", "s"),
    ("u_L2", r"$\|u-u_{\mathrm{ref}}\|_{L^2}$", "C2", "^"),
    ("u_H1", r"$\|u-u_{\mathrm{ref}}\|_{H^1}$", "C4", "v"),
    ("theta_L2", r"$\|\theta-\theta_{\mathrm{ref}}\|_{L^2}$", "C3", "D"),
]
# The temporal panel carries every field, phi included.
TEMPORAL_FIELDS = FIELDS
MU_KEY = "mu_L2"
MU_LABEL = r"$\|\mu-\mu_{\mathrm{ref}}\|_{L^2}$"
MU_FIELD = (MU_KEY, MU_LABEL, "0.5", "x")
MU_FIELD_SUPPL = (MU_KEY, MU_LABEL + r" (suppl.)", "0.5", "x")

# Row order of the reference-free table.
RATE_TABLE_FIELDS = (
    ("phi_L2", r"$\phi$, $L^2$"),
    ("phi_H1", r"$\phi$, $H^1$"),
    ("theta_L2", r"$\theta$, $L^2$"),
    ("u_L2", r"$u$, $L^2$"),
    ("u_H1", r"$u$, $H^1$"),
    ("mu_L2", r"$\mu$, $L^2$"),
)


def load_errors(path):
    """Rows of an errors CSV, coarse to fine.

    Each row holds the level label, dt and nx of the level, the error of
    every field (``phi_L2``, ...) and its observed rate (``p_phi_L2``, ...).
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row = {"level": raw["coarse"], "dt": float(raw["dt"]),
                   "nx": int(float(raw["nx"]))}
            for field in ERROR_FIELDS:
                row[field] = float(raw[f"e_{field}"])
                row[f"p_{field}"] = float(raw[f"p_ref_{field}"])
            rows.append(row)
    return rows


def load_rates(path):
    """Two finest reference-free rates of each field, from a diffs CSV."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    last_two = rows[-2:]
    return {field: (float(last_two[0][f"p_diff_{field}"]),
                    float(last_two[1][f"p_diff_{field}"]))
            for field in ERROR_FIELDS}


def slope_triangle(ax, h_anchor, e_anchor, order, dlog=0.28,
                   color="0.4"):
    """Right triangle of slope ``order`` in log-log axes, toward smaller h.

    Returns the vertical extent (low, high) so the caller can make room.
    """
    h0 = h_anchor
    h1 = h_anchor * 10 ** (-dlog)
    e0 = e_anchor
    e1 = e0 * (h1 / h0) ** order
    ax.plot([h0, h1, h1, h0], [e0, e1, e0, e0], color=color, lw=0.7)
    ax.annotate(str(order), xy=(h1, (e0 * e1) ** 0.5), xytext=(-2, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=7, color=color)
    return min(e0, e1), max(e0, e1)


def _envelope(xs, curves, h_lo, h_hi):
    """Highest and lowest value of any curve over [h_lo, h_hi], log-log interpolated."""
    lx = np.log10(np.asarray(xs, dtype=float))
    order = np.argsort(lx)
    probes = [np.log10(h_lo), np.log10(h_hi)] + [
        v for v in lx if np.log10(h_lo) <= v <= np.log10(h_hi)]
    hi, lo = -np.inf, np.inf
    for ys in curves:
        ly = np.log10(np.asarray(ys, dtype=float))
        vals = np.interp(probes, lx[order], ly[order])
        hi = max(hi, vals.max())
        lo = min(lo, vals.min())
    return 10.0 ** lo, 10.0 ** hi


def figure_eoc(rows, xkey, xlabel, outstem, time_label, fields=FIELDS,
               orders=(1, 2), mesh_ticks=False, mu_supplementary=False):
    """Log-log error plot with reference slope triangles.

    The triangles sit outside the band of the data: slope one above every
    curve, slope two below every curve, at the coarse end.
    """
    # 3.12 in is 0.48 of the text width, so the figure is included at its
    # natural size.
    fig, ax = plt.subplots(figsize=(3.12, 3.0), constrained_layout=True)
    xs = [r[xkey] for r in rows]
    mu_field = MU_FIELD_SUPPL if mu_supplementary else MU_FIELD
    all_fields = list(fields) + [mu_field]
    for key, label, color, marker in fields:
        ax.loglog(xs, [r[key] for r in rows], color=color,
                  marker=marker, ms=3, label=label)
    key, label, color, marker = mu_field
    ax.loglog(xs, [r[key] for r in rows], color=color, marker=marker,
              ms=3, ls="--", alpha=0.8, label=label)

    if len(xs) >= 2:
        # Width proportional to the x range of the study.
        decades = np.log10(max(xs) / min(xs))
        dlog = float(np.clip(0.30 * decades, 0.25, 0.60))
        h0 = max(xs)
        lo, hi = _envelope(xs, [[r[k] for r in rows]
                                for k, _, _, _ in all_fields],
                           h0 * 10 ** (-dlog), h0)
        extents = []
        for order in orders:
            anchor = hi * 1.9 if order == 1 else lo * 0.55
            extents.append(slope_triangle(ax, h0, anchor, order, dlog=dlog))
        # Room for the triangles, without cropping the data.
        data_lo = min(r[k] for r in rows for k, _, _, _ in all_fields)
        data_hi = max(r[k] for r in rows for k, _, _, _ in all_fields)
        ymin = min(min(e[0] for e in extents), data_lo) / 1.6
        ymax = max(max(e[1] for e in extents), data_hi) * 1.6
        ax.set_ylim(ymin, ymax)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(rf"error at ${time_label}$")
    if mesh_ticks:
        # One tick per refinement level, labelled by its mesh.
        ax.set_xticks(xs)
        ax.set_xticklabels([rf"$\frac{{1}}{{{int(r['nx'])}}}$"
                            for r in rows])
        ax.xaxis.set_minor_locator(NullLocator())
    # Minor ticks stay, their labels would overlap over this x range.
    ax.xaxis.set_minor_formatter(NullFormatter())
    # Legend below the axes: the curves fill the lower right corner.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
              frameon=False, fontsize=7, handlelength=1.6,
              columnspacing=1.0, handletextpad=0.4, borderpad=0.0)
    save_figure(fig, outstem)


def sci(x):
    """Format as $m \\times 10^{e}$; nan renders as --."""
    if x != x:
        return "--"
    if x == 0.0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    return f"${m:.2f} \\times 10^{{{e}}}$"


def rate_str(p):
    return "--" if p != p else f"${p:.2f}$"


def table_eoc(temporal_rows, spatial_rows, path):
    """Errors and observed rates of both studies, one block per study."""
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"study & level & $\|\phi-\phi_{\mathrm{ref}}\|_{L^2}$ & "
        r"$p(\phi,L^2)$ & $p(\phi,H^1)$ & $p(u,L^2)$ & $p(u,H^1)$ & "
        r"$p(\theta,L^2)$ \\",
        r"\midrule",
    ]

    def block(rows, study_name):
        for r in rows:
            lines.append(
                f"{study_name} & {r['level']} & {sci(r['phi_L2'])} & "
                f"{rate_str(r['p_phi_L2'])} & "
                f"{rate_str(r['p_phi_H1'])} & "
                f"{rate_str(r['p_u_L2'])} & "
                f"{rate_str(r['p_u_H1'])} & "
                f"{rate_str(r['p_theta_L2'])} \\\\")

    if temporal_rows:
        block(temporal_rows, "temporal")
    if temporal_rows and spatial_rows:
        lines.append(r"\midrule")
    if spatial_rows:
        block(spatial_rows, "spatial")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def table_instants(rates, path):
    """Reference-free rates at each instant, two entries per cell.

    ``rates[instant]`` maps ``"temporal"`` and ``"spatial"`` to the output of
    load_rates; each cell lists the two finest triples of the study.
    """
    header = " & ".join(f"${INSTANT_LABELS[t]}$" for t in INSTANTS)
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"field & " + header + r" \\",
        r"\midrule",
    ]
    for study in ("temporal", "spatial"):
        lines.append(
            rf"\multicolumn{{4}}{{l}}{{{study}, two finest triples}}\\")
        for field, name in RATE_TABLE_FIELDS:
            cells = []
            for instant in INSTANTS:
                a, b = rates[instant][study][field]
                cells.append(f"${a:.2f},\\,{b:.2f}$")
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
        if study == "temporal":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results",
                    help="results root (default: results)")
    ap.add_argument("--out", default="figures",
                    help="output directory (default: figures)")
    ap.add_argument("--instant", default="0.0500", choices=INSTANTS,
                    help="measuring instant of the figure and table "
                         "(default: 0.0500, the pre-arrest time t*)")
    args = ap.parse_args()

    out = Path(args.out)
    os.makedirs(out, exist_ok=True)
    base = Path(args.results) / "convergence"
    time_label = INSTANT_LABELS[args.instant]

    temporal_rows = load_errors(base / f"errors_temporal_t{args.instant}.csv")
    spatial_rows = load_errors(base / f"errors_spatial_t{args.instant}.csv")
    for r in spatial_rows:
        r["h"] = 1.0 / r["nx"]

    figure_eoc(temporal_rows, "dt", r"$\Delta t$",
               out / "fig_eoc_temporal", time_label=time_label,
               fields=TEMPORAL_FIELDS, orders=(1,), mu_supplementary=True)
    figure_eoc(spatial_rows, "h", r"$h=1/n_x$",
               out / "fig_eoc_spatial", time_label=time_label,
               fields=FIELDS, orders=(1, 2), mesh_ticks=True)
    table_eoc(temporal_rows, spatial_rows, out / "table_eoc.tex")

    rates = {}
    for instant in INSTANTS:
        rates[instant] = {
            study: load_rates(
                base / f"diffs_{study}_t{instant}.csv")
            for study in ("temporal", "spatial")
        }
    table_instants(rates, out / "table_eoc_instants.tex")


if __name__ == "__main__":
    main()
