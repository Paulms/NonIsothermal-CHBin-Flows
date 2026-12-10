"""Model and discretization parameters (notation of the paper, Sections 2-3).

Subscript 1 refers to phi = +1 and subscript 2 to phi = -1. The defaults
are the parameters of Section 5.1; the other experiments override a few
of them.
"""
from dataclasses import dataclass, asdict


@dataclass
class Params:
    # Time stepping
    dt: float = 0.0025
    Tend: float = 0.5

    # Huber regularization parameter of the plastic stress
    gamma: float = 1.0e3

    # Phase-dependent material constants (affine blend in phi)
    eta1: float = 1.0      # plastic viscosity
    eta2: float = 0.5
    rho1: float = 1.0      # density
    rho2: float = 0.5
    taus1: float = 0.06    # yield stress
    taus2: float = 0.02

    # Cahn-Hilliard block
    M0: float = 0.004      # constant mobility
    lmbda: float = 8.0e-4  # mixing energy density lambda

    # Thermal block
    theta_c: float = 1250.0      # critical temperature; interface width theta_c**(-1/2)
    lmbda_tilde: float = 5.0e-5  # latent-heat coefficient
    Cp: float = 1.0              # volumetric heat capacity
    kappa0: float = 1.0e-3       # heat conductivity
    theta_min: float = 125.0     # clipping range of theta in the coefficient laws
    theta_max: float = 12500.0
    beta_eta: float = 0.5        # Arrhenius rates of eta and taus in theta
    beta_tau: float = 0.5

    # External forcing (a space-time heat source is supplied by the case)
    gx: float = 0.0
    gy: float = 0.0
    fr: float = 0.0

    # Degree of the single quadrature rule used by every consistent
    # integral. One shared rule is what makes the discrete first law exact.
    qdeg: int = 6

    def as_dict(self):
        return asdict(self)
