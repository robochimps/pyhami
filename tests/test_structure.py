"""Structural tests: every surface is bound to its own molecule's coordinates.

Enforces the package layout rule documented in CONTRIBUTING.md. For every
molecule under ``src/pyhami/molecules/`` that has a ``pes/`` (potential energy
surface) or a ``dms/`` (dipole moment surface) package:

1. A ``coords/`` package exists alongside it.
2. Every coordinate system exported by that ``coords/`` package implements
   ``to_cartesian`` (i.e. it is not still abstract).
3. Every surface class exported by ``pes/`` or ``dms/`` that declares
   ``_coord_system_type`` references a class exported by *that molecule's own*
   ``coords/`` package, not a coordinate system from somewhere else.

No compiled Fortran and no network access needed.

Run from the repo root::

    PYTHONPATH=src pytest tests/test_structure.py -v
"""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).parent.parent / "src"
MOLECULES_ROOT = SRC_ROOT / "pyhami" / "molecules"

# Surface packages checked, and the base class their surfaces derive from.
SURFACE_KINDS = {
    "pes": ("pyhami.core.pes", "PES"),
    "dms": ("pyhami.core.dms", "DipoleSurface"),
}


def _import(dotted: str):
    """Import a dotted module path, adding SRC_ROOT to sys.path if needed."""
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    return importlib.import_module(dotted)


def _has_package(mol_dir: Path, name: str) -> bool:
    return (mol_dir / name / "__init__.py").exists()


def _surface_classes(mol_name: str, kind: str) -> list:
    """Concrete surface classes defined in, and exported by, molecules.<mol>.<kind>."""
    base_mod, base_name = SURFACE_KINDS[kind]
    base = getattr(_import(base_mod), base_name)
    mod = _import(f"pyhami.molecules.{mol_name}.{kind}")
    return [
        cls for _, cls in inspect.getmembers(mod, inspect.isclass)
        if issubclass(cls, base) and cls is not base
        and cls.__module__.startswith(f"pyhami.molecules.{mol_name}")
    ]


def _coord_classes(mol_name: str) -> set:
    """All CoordinateSystem subclasses exported by molecules.<mol>.coords."""
    from pyhami.core.coords import CoordinateSystem
    mod = _import(f"pyhami.molecules.{mol_name}.coords")
    return {
        cls for _, cls in inspect.getmembers(mod, inspect.isclass)
        if issubclass(cls, CoordinateSystem) and cls is not CoordinateSystem
    }


MOLECULES_WITH_SURFACES = [
    d for d in sorted(MOLECULES_ROOT.iterdir())
    if d.is_dir() and any(_has_package(d, k) for k in SURFACE_KINDS)
]
SURFACE_PACKAGES = [
    (d, kind) for d in MOLECULES_WITH_SURFACES for kind in SURFACE_KINDS
    if _has_package(d, kind)
]


def _skip_without_coords(mol_dir: Path) -> None:
    if not _has_package(mol_dir, "coords"):
        pytest.skip(f"coords/ missing for {mol_dir.name}: caught by test_coords_package_exists")


@pytest.mark.parametrize("mol_dir", MOLECULES_WITH_SURFACES, ids=lambda p: p.name)
def test_coords_package_exists(mol_dir: Path):
    """Every molecule with a pes/ or dms/ package also has a coords/ package."""
    kinds = [k for k in SURFACE_KINDS if _has_package(mol_dir, k)]
    assert _has_package(mol_dir, "coords"), (
        f"Molecule '{mol_dir.name}' has {'/'.join(kinds)} but no coords/ package.\n"
        f"Expected: {mol_dir / 'coords' / '__init__.py'}\n"
        f"See CONTRIBUTING.md for the required directory structure."
    )


@pytest.mark.parametrize("mol_dir", MOLECULES_WITH_SURFACES, ids=lambda p: p.name)
def test_coord_classes_implement_to_cartesian(mol_dir: Path):
    """Every CoordinateSystem exported by coords/ implements to_cartesian.

    ``to_cartesian`` is an ``@abstractmethod`` on CoordinateSystem, so a subclass
    that forgets to override it is still abstract and ``inspect.isabstract``
    catches the mistake before anyone instantiates it.
    """
    _skip_without_coords(mol_dir)
    for cls in _coord_classes(mol_dir.name):
        assert not inspect.isabstract(cls), (
            f"{cls.__name__} in pyhami.molecules.{mol_dir.name}.coords is still "
            f"abstract: it does not implement to_cartesian.\n"
            f"Add a to_cartesian(self, q) method that returns a (natoms, 3) "
            f"JAX array in the CoM frame. See CONTRIBUTING.md."
        )


@pytest.mark.parametrize(
    "mol_dir, kind", SURFACE_PACKAGES, ids=lambda v: v.name if isinstance(v, Path) else v
)
def test_surface_coord_system_type_in_own_coords(mol_dir: Path, kind: str):
    """Each surface's _coord_system_type is exported by the molecule's own coords/."""
    _skip_without_coords(mol_dir)
    mol_name = mol_dir.name
    coord_classes = _coord_classes(mol_name)
    for cls in _surface_classes(mol_name, kind):
        cst = cls._coord_system_type
        if cst is None:
            continue  # legacy surface without a type check
        assert cst in coord_classes, (
            f"{cls.__name__}._coord_system_type = {cst.__name__!r} "
            f"is not exported by pyhami.molecules.{mol_name}.coords.\n"
            f"Exported coord classes: {sorted(c.__name__ for c in coord_classes)}\n"
            f"The {kind.upper()} and its coordinate system must live in the same "
            f"molecule package. See CONTRIBUTING.md."
        )
