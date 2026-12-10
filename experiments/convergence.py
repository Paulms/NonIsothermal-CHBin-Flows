"""Section 5.2: self-convergence study on the smooth bubble (T = 0.25).

  temporal   64 x 64 mesh, nsteps = 10, 20, ..., 640; reference nsteps = 1280
  spatial    dt = T/160, nx = 8, 16, 32, 64; reference nx = 128

Every run stores HDF5 checkpoints at t = 0.025, 0.05 and T. Errors are
then computed against the reference (e_d, p_ref = log2(e_2d / e_d)) and
between successive levels (D_{d,d/2}, p_diff = log2(D_{2d,d} / D_{d,d/2})),
for phi (L2, H1), u (L2, H1), theta (L2) and mu (L2).

Usage:
  python convergence.py run temporal n0010         (one level)
  python convergence.py run temporal all           (all levels and the reference)
  python convergence.py errors temporal --time 0.05
Outputs errors_<study>_t<time>.csv and diffs_<study>_t<time>.csv in --out,
which feed Tables tab:eoc-temporal, tab:eoc-spatial, tab:eoc-instants
and Figure fig:eoc.
"""
import argparse
import csv
import math
import os
import sys

import firedrake as fd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nichbin import Params, Scheme, SNES_PARAMETERS, SmoothBubble, run, load_checkpoint

T = 0.25
TIMES = (0.025, 0.05, T)
SNES = dict(SNES_PARAMETERS, snes_rtol=1e-8, snes_atol=1e-8, snes_stol=1e-8, snes_max_it=300)
# label -> (nx, nsteps), ordered coarse to fine; the reference comes last.
LEVELS = {
    "temporal": {**{f"n{n:04d}": (64, n) for n in (10, 20, 40, 80, 160, 320, 640)},
                 "reference": (64, 1280)},
    "spatial": {**{f"nx{n:03d}": (n, 160) for n in (8, 16, 32, 64)},
                "reference_nx128": (128, 160)},
}
NORMS = (("phi", "L2"), ("phi", "H1"), ("u", "L2"), ("u", "H1"), ("theta", "L2"), ("mu", "L2"))


def run_level(study, label, out):
    nx, nsteps = LEVELS[study][label]
    case = SmoothBubble(nx=nx)
    scheme = Scheme(case.make_mesh(), case, Params(dt=T / nsteps, Tend=T),
                    solver_parameters=SNES)
    run(scheme, os.path.join(out, study, label), label, write_fields=False,
        snapshot_times=TIMES)


def load(study, label, out, t):
    return load_checkpoint(os.path.join(out, study, label, f"{label}_t{t:.4f}.h5"))


def errors(fine, coarse, same_mesh):
    """Norms of fine - coarse on the fine mesh. In the temporal study both
    runs share the mesh and the coarse data are copied dof by dof; in the
    spatial study the coarse fields are interpolated into the fine spaces."""
    (mesh_f, f), (mesh_c, c) = fine, coarse
    out = {}
    for name, norm in NORMS:
        g = fd.Function(f[name].function_space())
        if same_mesh:
            if (mesh_f.coordinates.dat.data_ro != mesh_c.coordinates.dat.data_ro).any():
                raise ValueError("temporal levels must share the mesh")
            g.dat.data[:] = c[name].dat.data_ro
        else:
            g.interpolate(c[name])
        out[f"{name}_{norm}"] = fd.errornorm(f[name], g, norm_type=norm)
    return out


def log2_rates(values):
    """log2(v_{k-1}/v_k), attached to the finer entry; nan for the first."""
    return [math.nan] + [math.log2(a / b) for a, b in zip(values, values[1:])]


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def postprocess(study, out, t):
    labels = list(LEVELS[study])
    data = {lab: load(study, lab, out, t) for lab in labels}
    same = study == "temporal"
    keys = [f"{n}_{m}" for n, m in NORMS]

    def table(pairs, prefix, rate):
        rows = [{"fine": fl, "coarse": cl,
                 "nx": LEVELS[study][cl][0], "dt": T / LEVELS[study][cl][1],
                 **{f"{prefix}_{k}": v for k, v in errors(data[fl], data[cl], same).items()}}
                for fl, cl in pairs]
        for k in keys:
            for row, p in zip(rows, log2_rates([r[f"{prefix}_{k}"] for r in rows])):
                row[f"{rate}_{k}"] = p
        return rows

    ref = labels[-1]
    tag = f"{study}_t{t:.4f}"
    write_csv(os.path.join(out, f"errors_{tag}.csv"),
              table([(ref, lab) for lab in labels[:-1]], "e", "p_ref"))
    write_csv(os.path.join(out, f"diffs_{tag}.csv"),
              table([(b, a) for a, b in zip(labels, labels[1:])], "D", "p_diff"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "errors"])
    ap.add_argument("study", choices=LEVELS)
    ap.add_argument("label", nargs="?", default="all", help="level label or 'all' (run only)")
    ap.add_argument("--time", type=float, default=None,
                    help="checkpoint time for 'errors' (default: all of 0.025, 0.05, T)")
    ap.add_argument("--out", default="results/convergence")
    a = ap.parse_args()
    if a.action == "run":
        labels = list(LEVELS[a.study]) if a.label == "all" else [a.label]
        for lab in labels:
            run_level(a.study, lab, a.out)
    else:
        for t in ([a.time] if a.time is not None else TIMES):
            postprocess(a.study, a.out, t)
