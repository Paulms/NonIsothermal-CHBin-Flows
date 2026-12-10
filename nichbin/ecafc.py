"""Entropy-conservative heat convection with algebraic flux correction.

The heat convection of eq. (cpg-heat) is assembled edgewise from the
convection matrix

    C_ij = -Cp int (u . grad varphi_i) varphi_j dx,

with i the test index and j the trial index. The UFL residual carries the
Galerkin flux form, which assembles to C theta. A SNES callback adds

    r_i = sum_{j != i} C_ij theta_ec(theta_i, theta_j)          (EC flux)
        + sum_{j != i} max{C_ij, 0, C_ji} (theta_i - theta_j)   (AFC)
        - sum_j C_ij theta_j                                    (remove Galerkin)

so that the assembled total is exactly the EC + AFC form. The theta block
of the Jacobian receives the analytic per-edge derivatives; the dependence
of C on u is treated by Picard inside Newton, which changes the
contraction rate but not the converged solution. Serial only.
"""
import numpy as np
import firedrake as fd
from firedrake import dot, grad
from petsc4py import PETSc

# Below this relative gap theta_ec falls back to the arithmetic mean.
_CLOSE_RTOL = 1.0e-8


# ---------------------------------------------------------------------------
# Pure numpy kernels on the CSR data of C
# ---------------------------------------------------------------------------

def theta_ec(a, b, need_derivs=False):
    """Harmonic-logarithmic (Tadmor) mean a b / L(a, b), L the logarithmic
    mean, extended by the arithmetic mean outside the positive orthant.
    Returns tec, or (tec, d tec/da, d tec/db)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    tec = 0.5 * (a + b)
    da = np.full_like(tec, 0.5)
    db = np.full_like(tec, 0.5)

    pos = (a > 0.0) & (b > 0.0)
    apart = np.abs(a - b) > _CLOSE_RTOL * (np.abs(a) + np.abs(b))
    m = pos & apart
    if np.any(m):
        am, bm = a[m], b[m]
        D = np.log(am) - np.log(bm)
        Lam = (am - bm) / D
        tec[m] = am * bm / Lam
        if need_derivs:
            dLam_da = (1.0 - Lam / am) / D
            dLam_db = (Lam / bm - 1.0) / D
            da[m] = bm / Lam - am * bm * dLam_da / Lam ** 2
            db[m] = am / Lam - am * bm * dLam_db / Lam ** 2
    if need_derivs:
        return tec, da, db
    return tec


def transpose_aligned(indptr, indices, data):
    """Values of C^T aligned with the CSR slots of C. Requires a
    structurally symmetric sparsity pattern."""
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    cols = np.asarray(indices)
    perm = np.lexsort((rows, cols))
    if not (np.array_equal(cols[perm], rows)
            and np.array_equal(rows[perm], cols)):
        raise ValueError("sparsity pattern is not structurally symmetric")
    return np.asarray(data)[perm]


def heat_correction(indptr, indices, Cdata, theta, need_jac=False):
    """Residual correction r and, optionally, its theta Jacobian in the
    CSR layout of C (diagonal slots hold d r_i / d theta_i)."""
    indptr = np.asarray(indptr)
    indices = np.asarray(indices)
    Cdata = np.asarray(Cdata, dtype=float)
    theta = np.asarray(theta, dtype=float)
    n = len(indptr) - 1

    rows = np.repeat(np.arange(n), np.diff(indptr))
    CT = transpose_aligned(indptr, indices, Cdata)

    off = indices != rows
    kd = np.flatnonzero(~off)
    if not np.array_equal(rows[kd], np.arange(n)):
        raise ValueError("CSR pattern must contain every diagonal entry once")

    i = rows[off]
    j = indices[off]
    Ck = Cdata[off]
    dmax = np.maximum(np.maximum(Ck, CT[off]), 0.0)  # AFC weights
    a = theta[i]
    b = theta[j]

    if need_jac:
        tec, dta, dtb = theta_ec(a, b, need_derivs=True)
    else:
        tec = theta_ec(a, b)

    r = np.zeros(n)
    np.add.at(r, i, Ck * tec + dmax * (a - b) - Ck * b)
    # Remove the Galerkin diagonal C_ii theta_i (nonzero only at Newton
    # iterates whose velocity is not exactly solenoidal).
    r[rows[kd]] -= Cdata[kd] * theta[rows[kd]]

    if not need_jac:
        return r

    Jdata = np.zeros_like(Cdata)
    Jdata[off] = Ck * dtb - Ck - dmax
    diag_acc = np.zeros(n)
    np.add.at(diag_acc, i, Ck * dta + dmax)
    Jdata[kd] += diag_acc - Cdata[kd]
    return r, Jdata


def ec_part(indptr, indices, Cdata, theta):
    """EC convective form c^n(theta, .) alone, as a nodal vector."""
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    off = indices != rows
    i, j = rows[off], indices[off]
    r = np.zeros(n)
    np.add.at(r, i, Cdata[off] * theta_ec(theta[i], theta[j]))
    return r


def afc_part(indptr, indices, Cdata, theta):
    """AFC form d^n(theta, .) alone, as a nodal vector."""
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    CT = transpose_aligned(indptr, indices, Cdata)
    off = indices != rows
    i, j = rows[off], indices[off]
    dmax = np.maximum(np.maximum(Cdata[off], CT[off]), 0.0)
    r = np.zeros(n)
    np.add.at(r, i, dmax * (theta[i] - theta[j]))
    return r


# ---------------------------------------------------------------------------
# Firedrake glue
# ---------------------------------------------------------------------------

class ConvectionMatrix:
    """Assembles C at a given velocity and returns CSR copies."""

    def __init__(self, S, V, prm, dxq):
        self._u = fd.Function(V)
        th, chi = fd.TrialFunction(S), fd.TestFunction(S)
        self._form = (-prm.Cp * th * dot(self._u, grad(chi))) * dxq

    def assemble(self, velocity):
        self._u.assign(velocity)
        mat = fd.assemble(self._form, mat_type="aij").petscmat
        indptr, indices, data = mat.getValuesCSR()
        return indptr.copy(), indices.copy(), data.copy()


class ECAFCCorrection:
    """SNES post-callbacks that turn the Galerkin heat convection into the
    EC + AFC form. Field order in W: 0 phi, 1 mu, 2 u, 3 p, 4 theta."""

    U_FIELD, THETA_FIELD = 2, 4

    def __init__(self, W, S, convection_matrix):
        if S.mesh().comm.size > 1:
            raise NotImplementedError("EC + AFC assembly is serial only")
        self._x = fd.Function(W)
        self.C = convection_matrix
        self._idx_theta = W.dof_dset.field_ises[self.THETA_FIELD].getIndices().copy()

    def _load(self, X):
        with self._x.dat.vec_wo as v:
            X.copy(v)
        theta = self._x.subfunctions[self.THETA_FIELD].dat.data_ro.copy()
        return theta, self.C.assemble(self._x.subfunctions[self.U_FIELD])

    def post_function(self, X, F):
        theta, (indptr, indices, data) = self._load(X)
        r = heat_correction(indptr, indices, data, theta)
        F.setValues(self._idx_theta, r, addv=PETSc.InsertMode.ADD_VALUES)
        F.assemble()

    def post_jacobian(self, X, J):
        theta, (indptr, indices, data) = self._load(X)
        _, Jdata = heat_correction(indptr, indices, data, theta, need_jac=True)
        g = self._idx_theta
        for i in range(len(indptr) - 1):
            sl = slice(indptr[i], indptr[i + 1])
            J.setValues([g[i]], g[indices[sl]], Jdata[sl],
                        addv=PETSc.InsertMode.ADD_VALUES)
        J.assemble()
