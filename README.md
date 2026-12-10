# Non-isothermal Cahn-Hilliard-Bingham flows

Firedrake code for the structure-preserving finite element scheme of

> S. González-Andrade and P. E. Méndez Silva, *A Non-isothermal, Variable-density
> Cahn-Hilliard-Bingham Model* (2026).

The model couples a Cahn-Hilliard phase field with a variable-density Bingham flow
(Huber-regularized plastic stress) and a heat equation with latent heat and
temperature-dependent viscosity and yield stress. Each time step solves one monolithic
nonlinear system for (φ, μ, u, p, θ):

- phase block: cPG(1) in time, AVF quotient for the quartic well, interfacial term at the
  right endpoint with its remainder returned to the heat equation as numerical dissipation;
- momentum: implicit Euler, antisymmetric convection with the mass flux ρu + J, implicit
  Huber stress with lagged coefficients;
- heat: implicit Euler, entropy-conservative (Tadmor) convective flux with algebraic flux
  correction, lumped zero-order terms, semi-lumped latent transport.

Discretization: Scott-Vogelius P2 / dP1 on the Alfeld split for (u, p), so div u_h = 0
pointwise, and P1 for (φ, μ, θ). The discrete first law holds exactly at the assembled
level, and the entropy inequality and the positivity of θ hold under the conditions of
the paper. The system is solved by semismooth Newton (PETSc SNES with backtracking) and
MUMPS. The edgewise convection assembly is serial.

## Layout

```
nichbin/              core package
  params.py           Params dataclass: all model and discretization parameters
  scheme.py           Scheme: spaces, residual, constitutive laws, step(), diagnostics
  ecafc.py            EC flux + AFC kernels (numpy) and their SNES callbacks
  latent.py           exact semi-lumped latent transport (SNES callbacks)
  cases.py            triangle (relaxing, rotating, heated) and disk test cases
  io.py               time loop, CSV / VTU output, HDF5 checkpoints
experiments/          one script per subsection of Sec. 5
  structure.py        Sec. 5.1  structure verification (Table tab:structure, Figs. dmp, entropy, fields, arrest)
  convergence.py      Sec. 5.2  temporal and spatial self-convergence (Tables tab:eoc-*, Fig. eoc)
  thermal.py          Sec. 5.3  thermally triggered yielding (Figs. thermal-fields, thermal-history)
plots/                matplotlib post-processing of results/ into figures/
tests/                fast checks of the kernels and of the discrete structure
```

## Installation

Firedrake is not installed from conda or `pip install`; follow
<https://www.firedrakeproject.org/install.html>. The results were produced and verified
with:

| Package | Version | Used for |
|---|---|---|
| Python | 3.14.6 | |
| firedrake | 2026.4.1 | finite elements (Alfeld macro elements, vertex quadrature), assembly, VTU and HDF5 output |
| PETSc / petsc4py | 3.25.0 | SNES, MUMPS |
| numpy | 2.5.0 | |
| tqdm | 4.68 | progress bars |
| matplotlib | 3.11.0 | `plots/` |
| vtk | 9.6.2 | reading VTU files in `plots/` |
| cmap | 0.7.2 | colormaps in `plots/` |
| pytest | 9.1 | `tests/` |

Inside the activated Firedrake environment:

```bash
pip install tqdm matplotlib vtk cmap pytest
python -m pytest tests -q          # about a minute
```

## Reproducing the paper

Run the commands from the repository root. Each run writes, in its own folder under
`results/`, a CSV with one row per step, a VTU series (`.pvd`) and a JSON file with the
parameters, solver tolerances, software versions and `MassPhi0`, the phase mass
M_0 of the interpolated initial datum (the CSV starts at step 1; the Table reports
the mass drift max_n |M_n − M_0| from it). CSV columns include `Energy`,
`EnergyDefect` and `EnergyTestResidual` (the first-law defect is their difference R),
`MassPhi`, `MassRho`, `Entropy` and the entropy production terms,
`EntropyInequalityMargin`, `MinTheta`, `MaxTheta`, `DivU_L2`, `PosCond` and `NewtonIts`.
The VTU files contain φ, μ, u, p, θ, ρ and `yielded` (+1 yielded, −1 rigid).

| Paper | Command |
|---|---|
| Sec. 5.1, Table and Figs. dmp, entropy, fields | `python experiments/structure.py --stage core` |
| Sec. 5.1, refinement controls quoted in the text | `python experiments/structure.py --stage robustness` |
| Sec. 5.2, temporal study | `python experiments/convergence.py run temporal all` |
| Sec. 5.2, spatial study | `python experiments/convergence.py run spatial all` |
| Sec. 5.2, errors and rates (all three instants) | `python experiments/convergence.py errors temporal` (and `spatial`) |
| Sec. 5.3 | `python experiments/thermal.py --all` |

Figures and tables:

```bash
python plots/plot_structure.py --results results --out figures      # fig_dmp, fig_entropy, table_structure.tex
python plots/plot_fields.py --results results --out figures         # fig_fields
python plots/thermal_metrics.py --results results                   # thermal_metrics.csv per run
python plots/plot_thermal.py --results results --out figures        # fig_thermal_fields, fig_thermal_history
python plots/plot_convergence.py --results results --out figures --instant 0.0500   # fig_eoc_*, tables
```

## Using the core for a new test

```python
from nichbin import Params, Scheme, RotatingTriangle, run
prm = Params(dt=2.5e-3, Tend=0.5, taus1=0.06, taus2=0.02)   # see params.py for all fields
case = RotatingTriangle(nx=32, u_amp=1.0)                     # or write a new case class
s = Scheme(case.make_mesh(), case, prm)                       # heat_convection="ec_afc" | "galerkin"
rows = run(s, "results/mytest", "mytest")                     # or call s.initialize(); s.step()
```

A case class supplies the mesh, the initial φ, u, θ, the boundary velocity and,
optionally, a heat source (see `cases.py`). Conventions: φ = +1 is phase 1 (ρ₁, η₁, τₛ₁)
and φ = −1 is phase 2. Coefficients are evaluated at the clipped fields
φ̂ = max(−1, min(φ, 1)) and θ̂ = max(θ_min, min(θ, θ_max)). The mesh must make the
assembled conductivity matrix a Z-matrix (nonobtuse triangles suffice); the scheme checks
this every step.

## License and citation

The code is released under the [MIT License](LICENSE). If you use it, please cite the
article (GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff)).
