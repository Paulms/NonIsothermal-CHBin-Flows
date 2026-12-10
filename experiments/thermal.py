"""Section 5.3: thermally triggered yielding.

The triangle relaxes at rest from the uniform temperature theta_c with a
fourfold yield stress (taus = 0.24, 0.08) and beta_tau = 4, so that it
arrests. A Gaussian heat pulse of width sigma_h = 0.2 centered at one
vertex, active on [0.25, 0.50] with C1 ramps of length 0.025, softens the
yield stress locally. Its amplitude F0 = 0.55 theta_c / 0.225 gives a
nominal peak temperature rise of 0.55 theta_c (Cp = 1). T = 1.25.

  H0    no heat source (reference)
  H1w   pulse at vertex C
  HAw   pulse at vertex A
  Hcw   pulse at vertex C, temperature-insensitive yield stress (beta_tau = 0)
  H1g   H1w with gamma = 1e4
  Hcg   Hcw with gamma = 1e4

H0, H1w, HAw and Hcw feed Figures fig_thermal_fields and fig_thermal_history;
H1g and Hcg give the regularization check quoted in the text.

Usage:  python thermal.py H1w   or   python thermal.py --all
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nichbin import Params, Scheme, HeatedTriangle, run

F0 = 0.55 * 1250.0 / 0.225
RUNS = {
    "H0": dict(heat_amp=0.0),
    "H1w": dict(heat_amp=F0, heat_vertex="C"),
    "HAw": dict(heat_amp=F0, heat_vertex="A"),
    "Hcw": dict(heat_amp=F0, heat_vertex="C", beta_tau=0.0),
    "H1g": dict(heat_amp=F0, heat_vertex="C", gamma=1.0e4),
    "Hcg": dict(heat_amp=F0, heat_vertex="C", beta_tau=0.0, gamma=1.0e4),
}


def run_one(label, outdir, nsaves):
    cfg = dict(RUNS[label])
    prm = Params(Tend=1.25, taus1=4 * 0.06, taus2=4 * 0.02,
                 beta_tau=cfg.pop("beta_tau", 4.0), gamma=cfg.pop("gamma", 1.0e3))
    case = HeatedTriangle(nx=32, heat_width=0.2, heat_t0=0.25, heat_t1=0.50,
                          heat_ramp=0.025, **cfg)
    scheme = Scheme(case.make_mesh(), case, prm)
    print(f"{label}: {scheme.dof_report()}")
    run(scheme, os.path.join(outdir, label), label, nsaves=nsaves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="results/thermal")
    ap.add_argument("--nsaves", type=int, default=50, help="number of VTU snapshots")
    a = ap.parse_args()
    labels = list(RUNS) if a.all else a.labels
    unknown = [l for l in labels if l not in RUNS]
    if not labels or unknown:
        ap.error(f"choose run labels from {list(RUNS)} or --all")
    for label in labels:
        run_one(label, a.out, a.nsaves)
