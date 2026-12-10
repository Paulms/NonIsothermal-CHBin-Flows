"""Structure-preservation figures and table of the paper (Section 5.1).

Reads the structure runs C0 to C4 from results/structure/<label>/<label>.csv
(and the initial phase mass MassPhi0 from <label>_metadata.json) and writes:
  fig_dmp.{pdf,png}       fig:dmp, nodal min and max of theta, C3 against C4
  fig_entropy.{pdf,png}   fig:entropy, total entropy of C3 and C4
  table_structure.tex     tab:structure, diagnostics of the five runs

C3 and C4 are the rotating runs with the EC flux plus AFC and with the
Galerkin specialization. The first-law defect in the table is
R = EnergyDefect - EnergyTestResidual (eq:first-law-defect). The mass drift
is max_n |M_n - M_0| with M_n = MassPhi and M_0 = MassPhi0 the mass of the
interpolated initial datum (prop:cpg-mass); the CSV has no t = 0 row.

Usage:
  python plots/plot_structure.py --results results --out figures
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from style import save_figure
import matplotlib.pyplot as plt

COLD, HOT = 1200.0, 1300.0  # initial temperature plateaus
TABLE_RUNS = (
    ("C0", r"relaxation, smooth $\theta^0$"),
    ("C1", r"relaxation, jump $\theta^0$, EC+AFC"),
    ("C2", r"relaxation, jump $\theta^0$, Galerkin"),
    ("C3", r"rotation, jump $\theta^0$, EC+AFC"),
    ("C4", r"rotation, jump $\theta^0$, Galerkin"),
)


def load_run(results, label):
    """Read the CSV history of one run as a dict of column arrays."""
    path = Path(results) / "structure" / label / f"{label}.csv"
    with open(path, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = np.array([[float(x) for x in row] for row in reader if row])
    data = {name: rows[:, k] for k, name in enumerate(header)}
    meta = Path(results) / "structure" / label / f"{label}_metadata.json"
    with open(meta, encoding="utf-8") as fh:
        data["MassPhi0"] = float(json.load(fh)["MassPhi0"])
    return data


def figure_dmp(ecafc, galerkin, outstem):
    """Two panels: nodal minimum and maximum of theta against time."""
    fig, (axmin, axmax) = plt.subplots(
        1, 2, figsize=(6.3, 2.5), constrained_layout=True)

    for ax, key, bound in ((axmin, "MinTheta", COLD),
                           (axmax, "MaxTheta", HOT)):
        ax.axhline(bound, color="0.55", lw=0.8, ls=":", zorder=1)
        ax.plot(galerkin["Time"], galerkin[key], color="C3",
                ls="--", label="Galerkin")
        ax.plot(ecafc["Time"], ecafc[key], color="C0",
                ls="-", label="EC flux + AFC")
        ax.set_xlabel(r"$t$")

    axmin.set_ylabel(r"$\min_i \theta_i^n$")
    axmax.set_ylabel(r"$\max_i \theta_i^n$")
    axmin.annotate(r"$\theta_{\mathrm{cold}}$",
                   xy=(0.02, COLD), xycoords=("axes fraction", "data"),
                   va="bottom", fontsize=8, color="0.35")
    axmax.annotate(r"$\theta_{\mathrm{hot}}$",
                   xy=(0.02, HOT), xycoords=("axes fraction", "data"),
                   va="top", fontsize=8, color="0.35")
    axmin.legend(loc="lower right", frameon=False)
    save_figure(fig, outstem)


def figure_entropy(ecafc, galerkin, outstem):
    """Total entropy relative to the first recorded step."""
    fig, ax = plt.subplots(figsize=(3.15, 2.5), constrained_layout=True)
    for data, color, ls, label in ((galerkin, "C3", "--", "Galerkin"),
                                   (ecafc, "C0", "-", "EC flux + AFC")):
        ax.plot(data["Time"], data["Entropy"] - data["Entropy"][0],
                color=color, ls=ls, label=label)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$S_h^n - S_h^{1}$")
    ax.legend(loc="lower right", frameon=False)
    save_figure(fig, outstem)


def sci(x):
    """Format as $m \\times 10^{e}$ (one decimal)."""
    if x == 0.0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    return f"${m:.1f} \\times 10^{{{e}}}$"


def table_structure(runs, path):
    """Booktabs table of the structure diagnostics of each run.

    Columns: maximal per-step first-law defect and maximal cumulative drift
    of that defect, both relative to the initial energy E_h^0; drift of the
    phase mass from the initial datum, max_n |M_n - M_0|; maximal velocity
    divergence; extreme nodal temperatures; and the mean Newton iteration
    count per step.
    """
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"run & $\max_n |R_h^n| / E_h^0$ & "
        r"$\max_n |\sum_{j\le n} R_h^j| / E_h^0$ & "
        r"$\max_n |\int_\Omega (\phi_h^n - \phi_h^0)|$ & "
        r"$\max_n \|\nabla\!\cdot u_h^n\|_{L^2}$ & "
        r"$\min_{n,i} \theta_i^n$ & $\max_{n,i} \theta_i^n$ & "
        r"Newton \\",
        r"\midrule",
    ]
    for label, data in runs:
        r = data["EnergyDefect"] - data["EnergyTestResidual"]
        defect = np.abs(r).max() / data["Energy"][0]
        cumulative = np.abs(np.cumsum(r)).max() / data["Energy"][0]
        drift = np.abs(data["MassPhi"] - data["MassPhi0"]).max()
        divu = data["DivU_L2"].max()
        tmin = data["MinTheta"].min()
        tmax = data["MaxTheta"].max()
        its = data["NewtonIts"].mean()
        lines.append(
            f"{label} & {sci(defect)} & {sci(cumulative)} & "
            f"{sci(drift)} & {sci(divu)} & "
            f"${tmin:.4f}$ & ${tmax:.4f}$ & ${its:.1f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results",
                        help="results root (default: results)")
    parser.add_argument("--out", default="figures",
                        help="output directory (default: figures)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {label: load_run(args.results, label) for label, _ in TABLE_RUNS}
    figure_dmp(runs["C3"], runs["C4"], out / "fig_dmp")
    figure_entropy(runs["C3"], runs["C4"], out / "fig_entropy")
    table_structure(
        [(text, runs[label]) for label, text in TABLE_RUNS],
        out / "table_structure.tex")


if __name__ == "__main__":
    main()
