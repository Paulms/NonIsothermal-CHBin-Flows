"""Fast checks (about a minute): EC/AFC kernels and the discrete structure
of a few time steps on a coarse mesh.  Run with  python -m pytest tests -q"""
import os
import sys

import firedrake as fd
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nichbin import Params, Scheme, RotatingTriangle, HeatedTriangle  # noqa: E402
from nichbin.ecafc import theta_ec, heat_correction  # noqa: E402


def test_tadmor_mean():
    """theta_ec(a, b) (ln a - ln b) = (a - b) (1/b - 1/a) ab, i.e. the flux is
    entropy conservative for the entropy variable 1/theta; and it is symmetric."""
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0.5, 2.0, 50), rng.uniform(0.5, 2.0, 50)
    tec = theta_ec(a, b)
    assert np.allclose(tec * (1.0 / b - 1.0 / a), np.log(a) - np.log(b), rtol=1e-12)
    assert np.allclose(tec, theta_ec(b, a))


def test_heat_correction_jacobian():
    """Analytic theta Jacobian of the EC/AFC correction against finite differences."""
    rng = np.random.default_rng(1)
    n = 6
    S = rng.normal(size=(n, n))
    C = S - S.T                        # skew, as for a solenoidal velocity
    indptr = np.arange(0, n * n + 1, n)
    indices = np.tile(np.arange(n), n)
    data = C.ravel()
    theta = rng.uniform(1.0, 2.0, n)
    _, J = heat_correction(indptr, indices, data, theta, need_jac=True)
    J = J.reshape(n, n)
    h = 1e-7
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        fd = (heat_correction(indptr, indices, data, theta + e)
              - heat_correction(indptr, indices, data, theta - e)) / (2 * h)
        assert np.allclose(J[:, j], fd, atol=1e-6)


@pytest.mark.parametrize("heat_convection", ["ec_afc", "galerkin"])
def test_structure_rotating(heat_convection):
    """Discrete first law, mass conservation, div u = 0, theta positivity and
    (EC + AFC only) the entropy inequality over three steps."""
    case = RotatingTriangle(nx=8)
    s = Scheme(case.make_mesh(), case, Params(Tend=0.0075), heat_convection=heat_convection)
    s.initialize()
    E0 = s._E
    M0 = fd.assemble(s.phi_old * s.dxq)   # MassPhi0, as written by io.run
    rows = [s.step() for _ in range(3)]
    for r in rows:
        assert r["SNESConvergedReason"] > 0
        assert abs(r["EnergyDefect"] - r["EnergyTestResidual"]) < 1e-12 * E0
        assert abs(r["MassPhi"] - M0) < 1e-12
        assert r["DivU_L2"] < 1e-10
        assert r["MinTheta"] > 0 and r["PosCond"] < s.prm.Cp
        if heat_convection == "ec_afc":
            assert r["EntropyInequalityMargin"] >= -1e-12


def test_heat_source_energy_balance():
    """With a heat source the first law includes the heat input dt (f_r, 1)."""
    case = HeatedTriangle(nx=8, heat_amp=3000.0, heat_t0=0.0, heat_t1=0.0075, heat_ramp=0.0025)
    s = Scheme(case.make_mesh(), case, Params(Tend=0.0075, taus1=0.24, taus2=0.08, beta_tau=4.0))
    s.initialize()
    rows = [s.step() for _ in range(3)]
    assert rows[1]["HeatInput"] > 0
    for r in rows:
        assert abs(r["EnergyDefect"] - r["EnergyTestResidual"]) < 1e-12 * s._E
