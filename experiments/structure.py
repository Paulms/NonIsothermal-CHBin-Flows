"""Section 5.1: structure verification on the triangle benchmark.

Runs (32 x 32 crossed mesh, dt = 0.0025 unless stated):
  core        C0  relaxation, smooth theta0                       T = 0.5
              C1  relaxation, sharp theta0                         T = 0.5
              C2  as C1 with Galerkin heat convection              T = 0.5
              C3  rotating vortex (u_amp = 1), sharp theta0        T = 0.5
              C4  as C3 with Galerkin heat convection              T = 0.5
  robustness  R1, R2  C3 / C4 with dt/2                            T = 0.05
              R3, R4  C3 / C4 on the 64 x 64 mesh                  T = 0.05

C0-C4 feed Table 1 and Figures fig_dmp, fig_entropy, fig_fields and
fig_arrest; the robustness runs give the refinement controls quoted in the
text.

Usage:  python structure.py C3            (one run)
        python structure.py --stage core  (a group of runs)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nichbin import Params, Scheme, RotatingTriangle, RelaxingTriangle, run

RELAX = dict(case=RelaxingTriangle)
ROT = dict(case=RotatingTriangle)

RUNS = {
    "C0": dict(RELAX, sharp_theta=False, Tend=0.5),
    "C1": dict(RELAX, Tend=0.5),
    "C2": dict(RELAX, Tend=0.5, heat_convection="galerkin"),
    "C3": dict(ROT, Tend=0.5),
    "C4": dict(ROT, Tend=0.5, heat_convection="galerkin"),
    "R1": dict(ROT, Tend=0.05, dt=0.00125),
    "R2": dict(ROT, Tend=0.05, dt=0.00125, heat_convection="galerkin"),
    "R3": dict(ROT, Tend=0.05, nx=64),
    "R4": dict(ROT, Tend=0.05, nx=64, heat_convection="galerkin"),
}
STAGES = {"core": ["C0", "C1", "C2", "C3", "C4"],
          "robustness": ["R1", "R2", "R3", "R4"]}


def run_one(label, outdir, nsaves):
    cfg = dict(RUNS[label])
    case = cfg.pop("case")(nx=cfg.pop("nx", 32), sharp_theta=cfg.pop("sharp_theta", True))
    prm = Params(dt=cfg.pop("dt", 0.0025), Tend=cfg.pop("Tend"))
    scheme = Scheme(case.make_mesh(), case, prm,
                    heat_convection=cfg.pop("heat_convection", "ec_afc"))
    print(f"{label}: {scheme.dof_report()}")
    run(scheme, os.path.join(outdir, label), label, nsaves=nsaves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--out", default="results/structure")
    ap.add_argument("--nsaves", type=int, default=50, help="number of VTU snapshots")
    a = ap.parse_args()
    labels = a.labels + (STAGES[a.stage] if a.stage else [])
    unknown = [l for l in labels if l not in RUNS]
    if not labels or unknown:
        ap.error(f"choose run labels from {list(RUNS)} or --stage")
    for label in labels:
        run_one(label, a.out, a.nsaves)
