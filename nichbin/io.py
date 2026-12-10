"""Output and time loop: CSV diagnostics, VTU fields, HDF5 checkpoints."""
import csv
import json
import math
import os
import platform
import subprocess
from dataclasses import asdict

import firedrake as fd
from firedrake.output import VTKFile
from tqdm import tqdm

from .scheme import blend, clip_phi, clip_theta, eps, fnorm


class FieldWriter:
    """Writes phi, mu, u, p, theta, rho and the yield indicator yielded
    (+1 where |Du| >= taus/gamma, -1 in the rigid zone) as P1 fields."""

    def __init__(self, scheme, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        mesh = scheme.mesh
        self.s = scheme
        self.file = VTKFile(path)
        S1 = fd.FunctionSpace(mesh, "CG", 1)
        V1 = fd.VectorFunctionSpace(mesh, "CG", 1)
        names = ("phi", "mu", "p", "theta", "rho", "yielded")
        self.f = {n: fd.Function(S1, name=n) for n in names}
        self.f["u"] = fd.Function(V1, name="u")

    def write(self, t):
        s, prm, f = self.s, self.s.prm, self.f
        phi, mu, u, p, theta = s.w.subfunctions
        f["phi"].interpolate(phi)
        f["mu"].interpolate(mu)
        f["u"].interpolate(u)
        f["p"].project(p)
        f["theta"].interpolate(theta)
        ph, th = clip_phi(phi), clip_theta(theta, prm)
        f["rho"].interpolate(blend(ph, prm.rho1, prm.rho2))
        taus = s.law.taus(prm, ph, th)
        f["yielded"].project(fd.conditional(fd.ge(fnorm(eps(u)), taus / prm.gamma), 1.0, -1.0))
        self.file.write(f["phi"], f["mu"], f["u"], f["p"], f["theta"], f["rho"],
                        f["yielded"], time=t)


def save_checkpoint(path, scheme, t):
    """Store the state (phi, mu, u, p, theta) at time t in an HDF5 checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with fd.CheckpointFile(path, "w") as chk:
        chk.save_mesh(scheme.mesh)
        for name, fun in zip(("phi", "mu", "u", "p", "theta"), scheme.w.subfunctions):
            fun.rename(name)
            chk.save_function(fun)
        chk.set_attr("/", "time", t)


def load_checkpoint(path, names=("phi", "mu", "u", "theta")):
    """Return (mesh, {name: Function}) from a checkpoint written above."""
    chk = fd.CheckpointFile(path, "r")
    mesh = chk.load_mesh()
    return mesh, {n: chk.load_function(mesh, n) for n in names}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(__file__)).strip()
    except Exception:
        return "unknown"


def write_metadata(path, scheme, extra=None):
    """Parameters, mesh, solver options and software versions of a run."""
    from importlib import metadata
    meta = {
        "params": asdict(scheme.prm),
        "case": {k: v for k, v in vars(scheme.case).items()},
        "heat_convection": scheme.heat_convection,
        "dofs": scheme.W.dim(),
        "snes_tolerances": scheme.solver.snes.getTolerances(),
        "python": platform.python_version(),
        "firedrake": metadata.version("firedrake"),
        "commit": git_commit(),
    }
    meta.update(extra or {})
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)


def run(scheme, outdir, name, nsaves=50, write_fields=True, snapshot_times=(),
        on_step=None):
    """Time loop up to prm.Tend. Writes <name>.csv (one row per step),
    <name>.pvd (nsaves field snapshots) and <name>_metadata.json in outdir.
    snapshot_times: times at which an HDF5 checkpoint is also written
    (used by the convergence study). Returns the list of rows."""
    prm = scheme.prm
    os.makedirs(outdir, exist_ok=True)
    root = os.path.join(outdir, name)
    scheme.initialize()
    # Initial phase mass M_0 = int phi_h^0 (same quadrature as MassPhi), the
    # reference of the mass drift max_n |M_n - M_0| (prop:cpg-mass).
    write_metadata(root + "_metadata.json", scheme,
                   {"MassPhi0": fd.assemble(scheme.phi_old * scheme.dxq)})
    nsteps = math.ceil(prm.Tend / prm.dt - 1e-9)
    save_every = max(1, nsteps // max(nsaves, 1))
    snaps = {round(t / prm.dt): t for t in snapshot_times}

    fields = FieldWriter(scheme, root + ".pvd") if write_fields else None
    if fields:
        fields.write(0.0)
    rows, writer = [], None
    with open(root + ".csv", "w", newline="") as fh:
        bar = tqdm(range(nsteps))
        for k in bar:
            row = scheme.step()
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            bar.set_description(f"t={row['Time']:.4f} its={row['NewtonIts']} "
                                f"dE={row['EnergyDefect']:.1e}")
            if fields and ((k + 1) % save_every == 0 or k == nsteps - 1):
                fields.write(round(row["Time"], 10))
            if k + 1 in snaps:
                save_checkpoint(os.path.join(outdir, f"{name}_t{snaps[k + 1]:.4f}.h5"),
                                scheme, row["Time"])
            if on_step:
                on_step(scheme, row)
    return rows
