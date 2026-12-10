"""Test cases: mesh, initial data, boundary data and optional heat source.

A case provides

    name                         label used in output file names
    make_mesh()                  Firedrake mesh
    initial_phi(mesh)            UFL expression for phi at t = 0
    initial_u(mesh)              UFL expression for u at t = 0
    initial_theta(mesh, prm)     UFL expression for theta at t = 0
    velocity_bc_value(mesh)      Dirichlet value of u on the whole boundary

and, optionally, heat_source(mesh, prm, t) with t a Firedrake Constant.
A new experiment only needs a new case class.
"""
import math
from dataclasses import dataclass

import firedrake as fd

S3 = math.sqrt(3.0)
# Vertices (counterclockwise) of the equilateral triangle of side 1/2
# centered in the unit square.
TRIANGLE = {"A": (0.25, 0.5 - S3 / 12.0),
            "B": (0.75, 0.5 - S3 / 12.0),
            "C": (0.50, 0.5 + S3 / 6.0)}


@dataclass
class RotatingTriangle:
    """Triangle of phase +1 in phase -1, no-slip walls, single-vortex
    initial velocity (Section 5.1, rotating case).

    phi0 = tanh(d / (sqrt(2) eps)), d the signed distance to the triangle.
    u0 derives from psi = (u_amp/pi) sin(pi x)^2 sin(pi y)^2, so it is
    solenoidal and vanishes on the boundary. theta0 is hot_frac*theta_c
    inside and cold_frac*theta_c outside, either as a nodal jump
    (sharp_theta) or blended with phi0.
    """
    name: str = "rotating"
    nx: int = 32
    interface_eps: float = 1250.0 ** -0.5
    u_amp: float = 1.0
    hot_frac: float = 1.04
    cold_frac: float = 0.96
    sharp_theta: bool = True

    def make_mesh(self):
        # Crossed diagonals: every triangle is nonobtuse, so the
        # conductivity matrix satisfies the Z-condition.
        return fd.UnitSquareMesh(self.nx, self.nx, diagonal="crossed")

    def signed_distance(self, mesh):
        """Signed distance to the triangle, positive inside."""
        x, y = fd.SpatialCoordinate(mesh)
        A, B, C = TRIANGLE["A"], TRIANGLE["B"], TRIANGLE["C"]

        def dist(p1, p2):
            ex, ey = p2[0] - p1[0], p2[1] - p1[1]
            ln = math.sqrt(ex * ex + ey * ey)
            return (ex * (y - p1[1]) - ey * (x - p1[0])) / ln

        return fd.min_value(dist(A, B), fd.min_value(dist(B, C), dist(C, A)))

    def initial_phi(self, mesh):
        d = self.signed_distance(mesh)
        return fd.tanh(d / (math.sqrt(2.0) * self.interface_eps))

    def initial_u(self, mesh):
        x, y = fd.SpatialCoordinate(mesh)
        pi = math.pi
        A = self.u_amp / pi
        return fd.as_vector((
            A * pi * fd.sin(pi * x) ** 2 * fd.sin(2.0 * pi * y),
            -A * pi * fd.sin(2.0 * pi * x) * fd.sin(pi * y) ** 2,
        ))

    def initial_theta(self, mesh, prm):
        if self.sharp_theta:
            d = self.signed_distance(mesh)
            return prm.theta_c * fd.conditional(
                fd.ge(d, 0.0), self.hot_frac, self.cold_frac)
        phi0 = self.initial_phi(mesh)
        return prm.theta_c * (self.cold_frac
                              + (self.hot_frac - self.cold_frac)
                              * 0.5 * (1.0 + phi0))

    def velocity_bc_value(self, mesh):
        return fd.Constant((0.0, 0.0))


@dataclass
class RelaxingTriangle(RotatingTriangle):
    """Same triangle and temperatures at rest: the flow is driven by the
    capillary and latent forces only (Section 5.1, relaxation case)."""
    name: str = "relax"
    u_amp: float = 0.0


@dataclass
class SmoothBubble(RotatingTriangle):
    """Disk of radius r0 instead of the triangle, smooth theta0, vortex of
    maximal speed u_amp (Section 5.2, convergence study)."""
    name: str = "bubble"
    interface_eps: float = 0.03
    u_amp: float = 0.2
    sharp_theta: bool = False
    xc: float = 0.5
    yc: float = 0.5
    r0: float = 0.25

    def signed_distance(self, mesh):
        x, y = fd.SpatialCoordinate(mesh)
        return self.r0 - fd.sqrt((x - self.xc) ** 2 + (y - self.yc) ** 2)


@dataclass
class HeatedTriangle(RelaxingTriangle):
    """Relaxing triangle at uniform temperature theta0_frac*theta_c, heated
    by a Gaussian source of width heat_width centered at one vertex and
    switched on over [heat_t0, heat_t1] with C1 ramps (Section 5.3)."""
    name: str = "heated"
    sharp_theta: bool = False
    theta0_frac: float = 1.0
    heat_amp: float = 0.0
    heat_vertex: str = "C"
    heat_width: float = 0.2
    heat_t0: float = 0.25
    heat_t1: float = 0.50
    heat_ramp: float = 0.025

    def initial_theta(self, mesh, prm):
        return fd.Constant(prm.theta_c * self.theta0_frac)

    def heat_source(self, mesh, prm, t):
        if self.heat_amp == 0.0:
            return None
        x, y = fd.SpatialCoordinate(mesh)
        xv, yv = TRIANGLE[self.heat_vertex]
        gaussian = fd.exp(-((x - xv) ** 2 + (y - yv) ** 2)
                          / (2.0 * self.heat_width ** 2))

        def smoothstep(s):
            return 3.0 * s ** 2 - 2.0 * s ** 3

        t0, t1, ramp = self.heat_t0, self.heat_t1, self.heat_ramp
        window = fd.conditional(
            fd.le(t, t0), 0.0,
            fd.conditional(
                fd.le(t, t0 + ramp), smoothstep((t - t0) / ramp),
                fd.conditional(
                    fd.le(t, t1 - ramp), 1.0,
                    fd.conditional(fd.le(t, t1), smoothstep((t1 - t) / ramp), 0.0))))
        return self.heat_amp * window * gaussian
