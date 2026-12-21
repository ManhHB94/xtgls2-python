"""xtgls2: general GLS estimators for large-N, fixed-T panel data (Python port of the Stata command)."""
from .model import XTGLS2, xtgls2
from .results import XTGLS2Results
from ._engine import XTGLS2Error

__version__ = "3.0.0"
__all__ = ["XTGLS2", "xtgls2", "XTGLS2Results", "XTGLS2Error", "__version__"]
