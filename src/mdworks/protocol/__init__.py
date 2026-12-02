"""Built-in OpenMM simulation protocols (Relax, Equilibrium, Desmond, Production).

The protocol classes are imported lazily (PEP 562) because their modules import
OpenMM and openmmtools, which take a long time to load.
"""

from importlib import import_module
from typing import TYPE_CHECKING

__all__ = ['MultiStage', 'Desmond', 'Relax', 'Equilibrium', 'Production']

# public name -> submodule that defines it
_LAZY = {
    'MultiStage': '.multistage',
    'Desmond': '.desmond',
    'Relax': '.relax',
    'Equilibrium': '.equilibrium',
    'Production': '.production',
}

if TYPE_CHECKING:  # pragma: no cover - for static type checkers and IDEs only
    from .multistage import MultiStage
    from .desmond import Desmond
    from .relax import Relax
    from .equilibrium import Equilibrium
    from .production import Production


def __getattr__(name: str):
    """Import a protocol class on first access and cache it.

    Args:
        name (str): attribute name requested from the subpackage.

    Raises:
        AttributeError: if `name` is not a protocol class.

    Returns:
        The requested protocol class.
    """
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazily imported names in ``dir(mdworks.protocol)``."""
    return sorted(set(globals()) | set(__all__))
