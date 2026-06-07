"""Structural CI test — enforces the coords/DMS pairing rule.

For every molecule that has a ``dms/`` package, this test verifies:

1. A ``coords/`` package exists alongside it.
2. Every coordinate system exported by that molecule's ``coords/`` package
   implements ``to_cartesian`` (i.e. is not still abstract).
3. Every DipoleSurface class in ``dms/__init__`` that declares
   ``_coord_system_type`` references a class that is exported from *that
   molecule's own* ``coords/`` package — not just any CoordinateSystem from
   anywhere in the codebase.

This turns the contribution rule documented in CONTRIBUTING.md into a
failing CI test that blocks any PR that adds a DMS without the matching
coordinate system.

Run from the repo root::

    PYTHONPATH=src pytest tests/keo_dms_binding.py -v
"""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from typing import Generator

import pytest

# Helpers

SRC_ROOT = Path(__file__).parent.parent / "src"
MOLECULES_ROOT = SRC_ROOT / "pyhami" / "molecules"


def _molecules_with_dms() -> Generator[Path, None, None]:
    """Yield molecule directories that contain a dms/ package."""
    for mol_dir in sorted(MOLECULES_ROOT.iterdir()):
        if mol_dir.is_dir() and (mol_dir / "dms" / "__init__.py").exists():
            yield mol_dir


def _import(dotted: str):
    """Import a dotted module path, adding SRC_ROOT to sys.path if needed."""
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    return importlib.import_module(dotted)


def _dms_classes(mol_name: str) -> list:
    """Return all concrete DipoleSurface subclasses exported by molecules.X.dms."""
    from pyhami.core.dms import DipoleSurface
    mod = _import(f"pyhami.molecules.{mol_name}.dms")
    return [
        cls for _, cls in inspect.getmembers(mod, inspect.isclass)
        if issubclass(cls, DipoleSurface) and cls is not DipoleSurface
        and cls.__module__.startswith(f"pyhami.molecules.{mol_name}")
    ]


def _coord_classes(mol_name: str) -> set:
    """Return all CoordinateSystem subclasses exported by molecules.X.coords."""
    from pyhami.core.coords import CoordinateSystem
    mod = _import(f"pyhami.molecules.{mol_name}.coords")
    return {
        cls for _, cls in inspect.getmembers(mod, inspect.isclass)
        if issubclass(cls, CoordinateSystem) and cls is not CoordinateSystem
    }


# Parametrize over molecules

MOLECULES_WITH_DMS = list(_molecules_with_dms())


@pytest.mark.parametrize("mol_dir", MOLECULES_WITH_DMS, ids=lambda p: p.name)
def test_coords_package_exists(mol_dir: Path):
    """Every molecule with a dms/ must also have a coords/ package."""
    coords_init = mol_dir / "coords" / "__init__.py"
    assert coords_init.exists(), (
        f"Molecule '{mol_dir.name}' has a dms/ package but no coords/ package.\n"
        f"Expected: {coords_init}\n"
        f"See CONTRIBUTING.md for the required directory structure."
    )


@pytest.mark.parametrize("mol_dir", MOLECULES_WITH_DMS, ids=lambda p: p.name)
def test_coord_classes_implement_to_cartesian(mol_dir: Path):
    """Every CoordinateSystem subclass exported by coords/ must implement to_cartesian.

    Since to_cartesian is declared @abstractmethod on CoordinateSystem, any
    subclass that forgets to override it is still abstract.  inspect.isabstract()
    returns True for such classes, catching the mistake before instantiation.
    """
    # Skip molecules that have no coords/ yet (already caught by the test above)
    if not (mol_dir / "coords" / "__init__.py").exists():
        pytest.skip(f"coords/ missing for {mol_dir.name} — caught by test_coords_package_exists")

    mol_name = mol_dir.name
    coord_classes = _coord_classes(mol_name)

    for cls in coord_classes:
        assert not inspect.isabstract(cls), (
            f"{cls.__name__} in pyhami.molecules.{mol_name}.coords is still "
            f"abstract — it does not implement to_cartesian.\n"
            f"Add a to_cartesian(self, q) method that returns a (natoms, 3) "
            f"JAX array in the CoM frame.\n"
            f"See CONTRIBUTING.md."
        )


@pytest.mark.parametrize("mol_dir", MOLECULES_WITH_DMS, ids=lambda p: p.name)
def test_dms_coord_system_type_in_own_coords(mol_dir: Path):
    """Each DMS._coord_system_type must be exported by the molecule's own coords/."""
    mol_name = mol_dir.name

    # Skip molecules that have no coords/ yet (already caught by the test above)
    if not (mol_dir / "coords" / "__init__.py").exists():
        pytest.skip(f"coords/ missing for {mol_name} — caught by test_coords_package_exists")

    dms_classes = _dms_classes(mol_name)
    coord_classes = _coord_classes(mol_name)

    for dms_cls in dms_classes:
        cst = dms_cls._coord_system_type
        if cst is None:
            # Legacy surface with no type check — skip for now
            continue
        assert cst in coord_classes, (
            f"{dms_cls.__name__}._coord_system_type = {cst.__name__!r} "
            f"is not exported by pyhami.molecules.{mol_name}.coords.\n"
            f"Exported coord classes: {[c.__name__ for c in coord_classes]}\n"
            f"The DMS and its coordinate system must live in the same molecule package.\n"
            f"See CONTRIBUTING.md."
        )
