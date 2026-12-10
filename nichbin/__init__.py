"""Structure-preserving finite element scheme for the non-isothermal,
variable-density Cahn-Hilliard-Bingham model (Firedrake)."""
from .params import Params
from .scheme import Scheme, SNES_PARAMETERS, default_laws, Laws
from .cases import RotatingTriangle, RelaxingTriangle, SmoothBubble, HeatedTriangle
from .io import run, FieldWriter, save_checkpoint, load_checkpoint
