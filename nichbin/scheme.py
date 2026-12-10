"""Monolithic structure-preserving scheme of Section 3 (eq. cpg-scheme).

Unknowns per step: (phi^n, mu^{n-1/2}, u^n, p^{n-1/2}, theta^n) in
Y_h x Y_h x X_h x Q_h x Y_h, where Y_h = P1 on the mesh and (X_h, Q_h) is
the Scott-Vogelius pair P2 / dP1 on the Alfeld split of each triangle, so
div u_h = 0 pointwise.

Time discretization: phi is affine in time and mu is the n-1/2 value
(cPG(1) for the phase block); u and theta use implicit Euler; p is the
n-1/2 value. The quartic well uses the AVF quotient, the interfacial term
is evaluated at the right endpoint and its remainder is returned to the
heat equation as the numerical dissipation Q_num. Coefficients
(M, kappa, eta, taus) are lagged and evaluated at the clipped fields.

All consistent integrals share one quadrature rule (dxq); the lumped
pairings (.,.)^h use vertex quadrature (dxL). The heat sources are built
from the same expressions and the same rule as the dissipative terms, so
the discrete first law holds exactly at the assembled level.

The nonlinear system is solved by semismooth Newton (PETSc SNES with
backtracking) and MUMPS. The EC + AFC heat convection (ecafc.py) and the
semi-lumped latent transport (latent.py) enter through SNES callbacks.
Serial only.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import firedrake as fd
import finat
from finat.point_set import PointSet
from firedrake import dmhooks
from firedrake import dot, grad, div, inner, sqrt
from petsc4py import PETSc

from .ecafc import ConvectionMatrix, ECAFCCorrection, afc_part
from .latent import SemiLumpedLatent

SNES_PARAMETERS = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "snes_linesearch_type": "bt",
    "snes_rtol": 1.0e-7,
    "snes_atol": 1.0e-6,
    "snes_stol": 0.0,
    "snes_max_it": 150,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_14": 100,
    # Null pivot detection for the constant pressure mode.
    "mat_mumps_icntl_24": 1,
    "mat_mumps_icntl_25": 0,
}


# ---------------------------------------------------------------------------
# Pointwise algebra
# ---------------------------------------------------------------------------

def eps(u):
    """Symmetric gradient Du."""
    return fd.sym(grad(u))


def fnorm(A):
    """Frobenius norm."""
    return sqrt(inner(A, A))


def blend(phi, val_plus, val_minus):
    """Affine blend: val_plus at phi = +1, val_minus at phi = -1."""
    return 0.5 * (val_plus - val_minus) * phi + 0.5 * (val_plus + val_minus)


def clip_phi(phi):
    return fd.min_value(fd.max_value(phi, -1.0), 1.0)


def clip_theta(theta, prm):
    return fd.min_value(fd.max_value(theta, prm.theta_min), prm.theta_max)


def rho_of(phi, prm):
    """Affine density. Called with the clipped phi wherever rho > 0 is needed."""
    return blend(phi, prm.rho1, prm.rho2)


def F_well(phi):
    """Double well F(phi) = (phi^2 - 1)^2 / 4."""
    return 0.25 * (phi * phi - 1.0) ** 2


def f_avf(a, b):
    """AVF quotient (F(a) - F(b)) / (a - b) of the quartic well."""
    return 0.25 * (a * a + b * b - 2.0) * (a + b)


def G_pot(phi):
    """Transition potential G(phi) = phi^2 / 2."""
    return 0.5 * phi * phi


def huber_stress(D, eta, taus, gamma):
    """Huber-regularized Bingham stress 2 eta D + taus gamma D / max(taus, gamma |D|)."""
    return 2.0 * eta * D + taus * gamma * D / fd.max_value(taus, gamma * fnorm(D))


# ---------------------------------------------------------------------------
# Constitutive laws
# ---------------------------------------------------------------------------

@dataclass
class Laws:
    """Coefficient laws evaluated at the clipped fields phi_hat, theta_hat."""
    M: Callable
    kappa: Callable
    eta: Callable
    taus: Callable


def default_laws():
    """Constant M and kappa; eta and taus blended in phi and decaying
    exponentially in (theta - theta_c)/theta_c (Section 5)."""
    def M(prm, ph, th):
        return fd.Constant(prm.M0)

    def kappa(prm, th):
        return fd.Constant(prm.kappa0)

    def eta(prm, ph, th):
        return blend(ph, prm.eta1, prm.eta2) * fd.exp(
            prm.beta_eta * (prm.theta_c - th) / prm.theta_c)

    def taus(prm, ph, th):
        return blend(ph, prm.taus1, prm.taus2) * fd.exp(
            prm.beta_tau * (prm.theta_c - th) / prm.theta_c)

    return Laws(M=M, kappa=kappa, eta=eta, taus=taus)


# ---------------------------------------------------------------------------
# Spaces and measures
# ---------------------------------------------------------------------------

def sv_spaces(mesh, degree=2):
    """Scott-Vogelius pair on the Alfeld split: continuous P_k / discontinuous P_{k-1}."""
    cell = mesh.ufl_cell()
    V = fd.VectorFunctionSpace(mesh, fd.FiniteElement("Lagrange", cell, degree, variant="alfeld"))
    Q = fd.FunctionSpace(mesh, fd.FiniteElement("Discontinuous Lagrange", cell, degree - 1,
                                                variant="alfeld"))
    return V, Q


def lumped_measure(mesh):
    """Vertex quadrature (weights |T|/3), i.e. the lumped pairing on P1 integrands."""
    rule = finat.quadrature.QuadratureRule(
        PointSet([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.full(3, 1.0 / 6.0))
    return fd.dx(scheme=rule, domain=mesh)


def conductivity_check(S, kappa, dxq, rtol=1.0e-12):
    """Assemble K_ij = int kappa grad varphi_j . grad varphi_i and raise if an
    off-diagonal entry is positive (Z-condition, needed for positivity and
    the entropy inequality). Returns the largest off-diagonal entry."""
    u, v = fd.TrialFunction(S), fd.TestFunction(S)
    K = fd.assemble(kappa * dot(grad(u), grad(v)) * dxq, mat_type="aij").petscmat
    indptr, indices, data = K.getValuesCSR()
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    off = np.asarray(data)[indices != rows]
    tol = rtol * max(float(np.max(np.abs(data), initial=0.0)), np.finfo(float).tiny)
    kmax = float(np.max(off, initial=-np.inf))
    if kmax > tol:
        raise ValueError(f"Z-condition fails: max off-diagonal K_ij = {kmax:.3e}")
    return kmax


# ---------------------------------------------------------------------------
# Scheme
# ---------------------------------------------------------------------------

class Scheme:
    """One monolithic nonlinear solve per time step.

    heat_convection: "ec_afc" (the scheme of the paper) or "galerkin" (the
    flux form with theta_ec replaced by theta_j, used in Section 5.1 as the
    comparison that preserves the first law but not entropy or the
    discrete maximum principle).
    diagnostics: if False, step() returns only the cheap quantities.
    """

    def __init__(self, mesh, case, prm, laws=None, heat_convection="ec_afc",
                 solver_parameters=None, diagnostics=True):
        if heat_convection not in ("ec_afc", "galerkin"):
            raise ValueError("heat_convection must be 'ec_afc' or 'galerkin'")
        if mesh.comm.size > 1:
            raise NotImplementedError("the edgewise assembly is serial only")
        self.mesh, self.case, self.prm = mesh, case, prm
        self.law = laws or default_laws()
        self.heat_convection = heat_convection
        self.diagnostics = diagnostics

        self.V, self.Q = sv_spaces(mesh)
        self.S = fd.FunctionSpace(mesh, "CG", 1)
        self.W = fd.MixedFunctionSpace([self.S, self.S, self.V, self.Q, self.S])
        self.dxq = fd.dx(degree=prm.qdeg, domain=mesh)
        self.dxL = lumped_measure(mesh)

        self.phi_old = fd.Function(self.S, name="phi_old")
        self.u_old = fd.Function(self.V, name="u_old")
        self.theta_old = fd.Function(self.S, name="theta_old")
        self.w = fd.Function(self.W, name="state")

        self.latent = SemiLumpedLatent(self.W, self.S, self.phi_old, self.dxq,
                                       latent_scale=prm.lmbda_tilde)
        self.bc = fd.DirichletBC(self.W.sub(2), case.velocity_bc_value(mesh), "on_boundary")
        self._build_residual()
        self.C = ConvectionMatrix(self.S, self.V, prm, self.dxq)

        # Pressure is determined up to a constant.
        nullspace = fd.MixedVectorSpaceBasis(
            self.W, [self.W.sub(0), self.W.sub(1), self.W.sub(2),
                     fd.VectorSpaceBasis(constant=True, comm=mesh.comm), self.W.sub(4)])

        callbacks = {"pre_function_callback": self.latent.update_from_snes,
                     "pre_jacobian_callback": self.latent.update_from_snes}
        post_jac = [self.latent.post_jacobian]
        if heat_convection == "ec_afc":
            ecafc = ECAFCCorrection(self.W, self.S, self.C)
            callbacks["post_function_callback"] = ecafc.post_function
            post_jac.append(ecafc.post_jacobian)

        def post_jacobian(X, J):
            for cb in post_jac:
                cb(X, J)
        callbacks["post_jacobian_callback"] = post_jacobian

        problem = fd.NonlinearVariationalProblem(self.F, self.w, bcs=[self.bc])
        self.solver = fd.NonlinearVariationalSolver(
            problem, solver_parameters=solver_parameters or SNES_PARAMETERS,
            nullspace=nullspace, transpose_nullspace=nullspace,
            options_prefix="cpg", **callbacks)

        if diagnostics:
            self._field_indices = [iset.getIndices().copy()
                                   for iset in self.W.dof_dset.field_ises]
            self._energy_test = fd.Function(self.W)
            self._chi = fd.Function(self.S)

    # -- residual ------------------------------------------------------------
    def _build_residual(self):
        prm, dxq, dxL, dt = self.prm, self.dxq, self.dxL, self.prm.dt
        lam, lt = prm.lmbda, prm.lmbda_tilde

        phi, mu, u, p, theta = fd.split(self.w)
        psi, omega, v, q, chi = fd.TestFunctions(self.W)
        phi0, u0, theta0 = self.phi_old, self.u_old, self.theta_old
        phimid = 0.5 * (phi + phi0)

        # Lagged coefficients at the clipped old state
        phih0 = clip_phi(phi0)
        thh0 = clip_theta(theta0, prm)
        M_lag = self.law.M(prm, phih0, thh0)
        kappa_lag = self.law.kappa(prm, thh0)
        eta_lag = self.law.eta(prm, phih0, thh0)
        taus_lag = self.law.taus(prm, phih0, thh0)

        rho_n = rho_of(clip_phi(phi), prm)
        rho_o = rho_of(phih0, prm)
        Jn = -0.5 * (prm.rho1 - prm.rho2) * M_lag * grad(mu)   # diffusive mass flux
        gvec = fd.as_vector((prm.gx, prm.gy))

        # Heat source: from the case (evaluated at t^n) or the constant prm.fr
        self._t = fd.Constant(0.0)
        fr = None
        if hasattr(self.case, "heat_source"):
            fr = self.case.heat_source(self.mesh, prm, self._t)
        self._source = fr is not None or prm.fr != 0.0
        if fr is None:
            fr = fd.Constant(prm.fr)

        Du = eps(u)
        tau_g = huber_stress(Du, eta_lag, taus_lag, prm.gamma)
        dtG = (G_pot(phi) - G_pot(phi0)) / dt

        # Phase equation
        F_phase = ((phi - phi0) / dt * psi
                   - inner(u * phimid, grad(psi))
                   + M_lag * dot(grad(mu), grad(psi))) * dxq

        # Chemical potential: AVF well, right-endpoint interfacial term,
        # lumped latent term
        F_mu = (mu * omega
                - lam * prm.theta_c * f_avf(phi, phi0) * omega
                - lam * dot(grad(phi), grad(omega))) * dxq \
            - lt * theta * phimid * omega * dxL

        # Momentum: skew inertia pair with density correction, antisymmetric
        # convection with the mass flux rho u0 + J, Huber stress, capillary
        # and latent forces, gravity
        wflux = rho_o * u0 + Jn
        F_mom = ((1.0 / dt) * inner(rho_n * u - rho_o * u0, v)
                 - (0.5 / dt) * inner((rho_n - rho_o) * u, v)
                 + 0.5 * inner(dot(grad(u), wflux), v)
                 - 0.5 * inner(dot(grad(v), wflux), u)
                 + inner(tau_g, eps(v))
                 - p * div(v)
                 + inner(phimid * grad(mu), v)
                 + lt * theta * phimid * inner(grad(phimid), v)
                 - inner(rho_o * gvec, v)) * dxq

        F_div = div(u) * q * dxq

        # Heat equation. Q_phys: viscoplastic and diffusive dissipation,
        # Q_num: remainder of the right-endpoint interfacial term.
        Qphys = inner(tau_g, Du) + M_lag * dot(grad(mu), grad(mu))
        Qnum = (lam / (2.0 * dt)) * dot(grad(phi - phi0), grad(phi - phi0))
        F_heat = prm.Cp * (theta - theta0) / dt * chi * dxL \
            - prm.Cp * theta * dot(u, grad(chi)) * dxq \
            + kappa_lag * dot(grad(theta), grad(chi)) * dxq \
            - (Qphys + Qnum) * chi * dxq \
            - lt * theta * dtG * chi * dxL \
            - fr * chi * dxq
        F_heat -= lt * theta * self.latent.gbar * chi * dxL   # semi-lumped latent transport

        self.F = F_phase + F_mu + F_mom + F_div + F_heat
        self._Qphys, self._Qnum, self._kappa_lag = Qphys, Qnum, kappa_lag
        self._fr, self._dtG, self._rho_o = fr, dtG, rho_o

    # -- discrete energy and entropy -------------------------------------------
    def energy(self, phi, u, theta):
        """Discrete total energy: kinetic (clipped rho) + interfacial + well
        on dxq, plus the lumped thermal content Cp theta."""
        prm = self.prm
        rho = rho_of(clip_phi(phi), prm)
        e = (0.5 * rho * dot(u, u)
             + 0.5 * prm.lmbda * dot(grad(phi), grad(phi))
             + prm.lmbda * prm.theta_c * F_well(phi))
        return fd.assemble(e * self.dxq) + fd.assemble(prm.Cp * theta * self.dxL)

    def entropy(self, phi, theta):
        """Lumped total entropy (Cp ln theta - lmbda_tilde G(phi), 1)^h."""
        prm = self.prm
        return fd.assemble((prm.Cp * fd.ln(theta) - prm.lmbda_tilde * G_pot(phi)) * self.dxL)

    # -- driver API ------------------------------------------------------------
    def initialize(self):
        prm = self.prm
        self.phi_old.interpolate(self.case.initial_phi(self.mesh))
        self.u_old.interpolate(self.case.initial_u(self.mesh))
        self.theta_old.interpolate(self.case.initial_theta(self.mesh, prm))
        phi_w, mu_w, u_w, _, th_w = self.w.subfunctions
        phi_w.assign(self.phi_old)
        u_w.assign(self.u_old)
        th_w.assign(self.theta_old)
        mu_w.assign(self._initial_mu())
        self.t, self.k = 0.0, 0
        self._E = self.energy(self.phi_old, self.u_old, self.theta_old)
        self._S = self.entropy(self.phi_old, self.theta_old)
        conductivity_check(self.S, self._kappa_lag, self.dxq)

    def _initial_mu(self):
        """Newton warm start for mu: L2 projection of the chemical potential at phi^0."""
        prm, phi0, th0 = self.prm, self.phi_old, self.theta_old
        mu, om = fd.TrialFunction(self.S), fd.TestFunction(self.S)
        L = (prm.lmbda * prm.theta_c * (phi0 ** 3 - phi0) * om
             + prm.lmbda * dot(grad(phi0), grad(om))) * self.dxq \
            + prm.lmbda_tilde * th0 * phi0 * om * self.dxL
        mu0 = fd.Function(self.S)
        fd.solve(mu * om * self.dxq == L, mu0, solver_parameters={
            "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"})
        return mu0

    def step(self):
        """Advance one step and return a dict of diagnostics.

        energy_defect = E^n + (1/2)||sqrt(rho^{n-1})(u^n - u^{n-1})||^2 - E^{n-1}
        - dt (f_r, 1) - dt (rho^{n-1} g, u^n) is the residual of the discrete
        first law; energy_test_residual is the part of it explained by the
        nonzero SNES residual, so their difference R measures the scheme alone.
        """
        prm = self.prm
        self.k += 1
        self.t = self.k * prm.dt
        self._t.assign(self.t)     # the source is evaluated at t^n
        conductivity_check(self.S, self._kappa_lag, self.dxq)

        self.latent.update_from_function(self.w)
        self.solver.solve()
        snes = self.solver.snes
        phi, mu, u, p, theta = self.w.subfunctions
        self.latent.update_from_function(self.w)

        E = self.energy(phi, u, theta)
        kin_jump = fd.assemble(0.5 * self._rho_o * inner(u - self.u_old, u - self.u_old) * self.dxq)
        heat_input = prm.dt * float(fd.assemble(self._fr * self.dxq)) if self._source else 0.0
        work = heat_input
        if prm.gx != 0.0 or prm.gy != 0.0:
            gvec = fd.as_vector((prm.gx, prm.gy))
            work += prm.dt * float(fd.assemble(inner(self._rho_o * gvec, u) * self.dxq))
        S = self.entropy(phi, theta)
        th = theta.dat.data_ro

        out = {
            "Time": self.t,
            "NewtonIts": snes.getIterationNumber(),
            "SNESConvergedReason": int(snes.getConvergedReason()),
            "Energy": E,
            "KineticJump": kin_jump,
            "HeatInput": heat_input,
            "EnergyDefect": E + kin_jump - self._E - work,
            "Entropy": S,
            "EntropyIncrement": S - self._S,
            "MinTheta": float(th.min()),
            "MaxTheta": float(th.max()),
            "MassPhi": fd.assemble(phi * self.dxq),
            "MassRho": fd.assemble(rho_of(phi, prm) * self.dxq),  # unclipped: conserved
            "DivU_L2": math.sqrt(abs(fd.assemble(div(u) * div(u) * fd.dx))),
            "PosCond": self.positivity_lhs(phi),
        }
        if self.diagnostics:
            out.update(self._residual_diagnostics(phi, mu, u, p, theta))
            out.update(self._entropy_budget(u, theta, out))

        self.phi_old.assign(phi)
        self.u_old.assign(u)
        self.theta_old.assign(theta)
        self._E, self._S = E, S
        return out

    # -- diagnostics -------------------------------------------------------------
    def positivity_lhs(self, phi):
        """dt max_i [lmbda_tilde (d_tG_i + gbar_i)]_+; the positivity lemma
        for theta requires it to stay below Cp."""
        prm = self.prm
        dtG = 0.5 * (phi.dat.data_ro ** 2 - self.phi_old.dat.data_ro ** 2) / prm.dt
        r = prm.lmbda_tilde * (dtG + self.latent.gbar.dat.data_ro)
        return prm.dt * max(float(r.max()), 0.0)

    def _residual_diagnostics(self, phi, mu, u, p, theta):
        """Reevaluate the accepted SNES residual r once and pair it with the
        energy test function z_E = (mu, -(phi^n - phi^{n-1})/dt, u, p, 1)
        and with the entropy test function 1/theta (heat block)."""
        snes = self.solver.snes
        z = self._energy_test.subfunctions
        z[0].assign(mu)
        z[1].interpolate(-(phi - self.phi_old) / self.prm.dt)
        z[2].assign(u)
        z[3].assign(p)
        z[4].assign(1.0)
        self.bc.zero(self._energy_test)

        with self.w.dat.vec_ro as x:
            r = x.duplicate()
            with dmhooks.add_hooks(snes.getDM(), self.solver, appctx=self.solver._ctx):
                snes.computeFunction(x, r)
        heat_block = r.getValues(self._field_indices[4])
        with self._energy_test.dat.vec_ro as zv:
            energy_test = self.prm.dt * float(r.dot(zv))
        r.destroy()
        return {"EnergyTestResidual": energy_test,
                "EntropyTestResidual": float(np.dot(heat_block, 1.0 / theta.dat.data_ro)),
                "SNESFunctionNorm": float(snes.getFunctionNorm())}

    def _entropy_budget(self, u, theta, out):
        """Entropy production terms tested with chi = I_h(1/theta^n). The
        entropy inequality of Section 3 states EntropyInequalityMargin >= 0
        (EC + AFC only); EntropyIdentityResidual checks the budget closes."""
        prm = self.prm
        self._chi.dat.data_wo[:] = 1.0 / theta.dat.data_ro
        chi, th = self._chi, theta.dat.data_ro
        indptr, indices, cdata = self.C.assemble(u)
        if self.heat_convection == "ec_afc":
            prod_afc = -float(np.dot(chi.dat.data_ro, afc_part(indptr, indices, cdata, th)))
            prod_afc_identity = prod_afc
        else:
            prod_afc, prod_afc_identity = float("nan"), 0.0
        prod_q = float(fd.assemble(self._Qphys * chi * self.dxq))
        prod_num = float(fd.assemble(self._Qnum * chi * self.dxq))
        prod_kappa = -float(fd.assemble(self._kappa_lag * dot(grad(theta), grad(chi)) * self.dxq))
        source = float(fd.assemble(self._fr * chi * self.dxq))
        thermal = float(fd.assemble(prm.Cp * (theta - self.theta_old) / prm.dt * chi * self.dxL))
        latent = float(fd.assemble(prm.lmbda_tilde * self._dtG * self.dxL))
        production = prod_afc_identity + prod_kappa + prod_q + prod_num + source
        return {
            "EntropyProductionQ": prod_q,
            "EntropyProductionNum": prod_num,
            "EntropyProductionKappa": prod_kappa,
            "EntropyProductionAFC": prod_afc,
            "EntropySource": source,
            "EntropyIdentityResidual": (thermal - prod_afc_identity - prod_kappa - prod_q
                                        - prod_num - latent - source),
            "EntropyInequalityMargin": out["EntropyIncrement"] - prm.dt * production,
        }

    def dof_report(self):
        return (f"{self.W.dim()} dofs (Y_h = {self.S.dim()} x3, "
                f"X_h = {self.V.dim()}, Q_h = {self.Q.dim()})")
