"""Exact nodal assembly of the semi-lumped latent transport.

For theta, chi in Y_h = P1 the pairing (I_h(theta chi), g^n) equals
(theta chi, gbar_h)^h, where gbar_h is the P1 function with nodal values

    gbar_i = (1/m_i) int g^n varphi_i dx,    g^n = phi^{n-1/2} u . grad phi^{n-1/2}.

The weights b_i = int g^n varphi_i dx are rebuilt from the current SNES
iterate before every residual and Jacobian assembly. The UFL derivative
gives the theta block; a post-Jacobian callback adds the derivatives of
b_i with respect to phi and u. Serial only.
"""
import firedrake as fd
from firedrake import dot, grad
from petsc4py import PETSc


def latent_transport_weight(phi, phi_old, u):
    """g^n for G(phi) = phi**2/2, evaluated at the midpoint phi^{n-1/2}."""
    phimid = 0.5 * (phi + phi_old)
    return phimid * dot(u, grad(phimid))


class SemiLumpedLatent:
    PHI_FIELD, U_FIELD, THETA_FIELD = 0, 2, 4

    def __init__(self, W, S, phi_old, dxq, latent_scale):
        if S.mesh().comm.size > 1:
            raise NotImplementedError("semi-lumped latent assembly is serial only")
        self.latent_scale = latent_scale
        self._x = fd.Function(W)
        self.gbar = fd.Function(S, name="latent_patch_average")

        fields = fd.split(self._x)
        test = fd.TestFunction(S)
        g = latent_transport_weight(fields[self.PHI_FIELD], phi_old,
                                    fields[self.U_FIELD])
        self._b_form = g * test * dxq
        self._b_jac_form = fd.derivative(self._b_form, self._x, fd.TrialFunction(W))
        self._b = fd.assemble(self._b_form)
        self._mass = fd.assemble(fd.Constant(1.0) * test * dxq)
        self._idx_theta = W.dof_dset.field_ises[self.THETA_FIELD].getIndices().copy()
        self._update()

    @property
    def masses(self):
        """Lumped nodal masses m_i = int varphi_i dx."""
        return self._mass.dat.data_ro

    def _update(self):
        fd.assemble(self._b_form, tensor=self._b)
        self.gbar.dat.data_wo[:] = self._b.dat.data_ro / self._mass.dat.data_ro

    def update_from_snes(self, X):
        """Pre-function / pre-Jacobian callback: refresh from the iterate X."""
        with self._x.dat.vec_wo as work:
            X.copy(work)
        self._update()

    def update_from_function(self, state):
        """Refresh from a mixed Function (before a solve, after convergence)."""
        self._x.assign(state)
        self._update()

    def post_jacobian(self, X, J):
        """Add -lmbda_tilde theta_i d b_i / d(phi, u) to the heat rows."""
        with self._x.dat.vec_wo as work:
            X.copy(work)
        theta = self._x.subfunctions[self.THETA_FIELD].dat.data_ro
        B = fd.assemble(self._b_jac_form, mat_type="aij").petscmat
        indptr, indices, data = B.getValuesCSR()
        # gbar_h is a coefficient of the base form, so these entries may
        # fall outside the preallocated sparsity.
        J.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATIONS, True)
        J.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        J.setOption(PETSc.Mat.Option.UNUSED_NONZERO_LOCATION_ERR, False)
        for i in range(len(indptr) - 1):
            sl = slice(indptr[i], indptr[i + 1])
            J.setValues([self._idx_theta[i]], indices[sl],
                        -self.latent_scale * theta[i] * data[sl],
                        addv=PETSc.InsertMode.ADD_VALUES)
        J.assemble()
