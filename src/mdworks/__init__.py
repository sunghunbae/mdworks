"""mdworks: preparation and equilibration of molecular complexes for MD simulations.

The public classes are imported lazily (PEP 562) so that ``import mdworks`` and the
``mdworks`` command line stay fast: heavy dependencies such as RDKit, OpenMM,
PDBFixer, PDB2PQR and OpenFF are only loaded when a class is first accessed.
"""

from importlib import import_module
from typing import TYPE_CHECKING

__all__ = ['Editor', 'ReadyPipeline', 'ValidComplex', 'Diagnosis', '__version__']

# public name -> submodule that defines it
_LAZY = {
    'Editor': '.editor',
    'ReadyPipeline': '.ready',
    'ValidComplex': '.validcomplex',
    'Diagnosis': '.diagnosis',
}

if TYPE_CHECKING:  # pragma: no cover - for static type checkers and IDEs only
    from .editor import Editor
    from .ready import ReadyPipeline
    from .validcomplex import ValidComplex
    from .diagnosis import Diagnosis


def __getattr__(name: str):
    """Import a public class or ``__version__`` on first access and cache it.

    Args:
        name (str): attribute name requested from the package.

    Raises:
        AttributeError: if `name` is not a public attribute of the package.

    Returns:
        The requested class, or the installed package version string.
    """
    if name == '__version__':
        from importlib.metadata import version
        value = version('mdworks')
    elif name in _LAZY:
        value = getattr(import_module(_LAZY[name], __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazily imported names in ``dir(mdworks)``."""
    return sorted(set(globals()) | set(__all__))
