"""Layout, naming and metadata of the ready-to-use coordinate systems in pyhami.coords.

See CONTRIBUTING.md, "Naming coordinate systems".
"""
import importlib
import inspect
import re

import jax.numpy as jnp
import pytest

import pyhami.coords as C
from pyhami.core.coords import CoordinateSystem
from pyhami.masses import Atom, molecular_masses

FAMILIES = ("Valence", "Jacobi", "Radau", "Cartesian", "ZMatrix")
NAME_RE = re.compile(r"^(?P<family>%s)(?P<variant>(?:[A-Z][a-z]+)*)$" % "|".join(FAMILIES))

# topology module -> (topology base class name, natoms); None for generic
TOPOLOGIES = {
    "xyz": ("XYZ", 3),
    "xy2": ("XY2", 3),
    "x2y2": ("X2Y2", 4),
    "zxy2": ("ZXY2", 4),
    "xy3": ("XY3", 4),
    "zxy3": ("ZXY3", 5),
    "generic": None,
}

# class -> (masses, a geometry q)
CASES = {
    C.xy2.Valence: ([Atom.S, Atom.H, Atom.H], [1.34, 1.34, 1.61]),
    C.xyz.Valence: ([Atom.C, Atom.O, Atom.S], [1.16, 1.56, 3.0]),
    C.xyz.Jacobi: ([Atom.H, Atom.C, Atom.N], [1.15, 2.0, 0.3]),
    C.x2y2.Valence: ([Atom.O, Atom.O, Atom.H, Atom.H], [1.45, 0.96, 0.96, 1.76, 1.76, 2.1]),
    C.zxy2.Valence: ([Atom.C, Atom.O, Atom.H, Atom.H], [1.2, 1.1, 1.1, 2.1, 2.1, 0.0]),
    C.xy3.ValenceUmbrella: ([Atom.N, Atom.H, Atom.H, Atom.H], [1.01, 1.01, 1.01, 0.0, 0.0, 0.4]),
    C.zxy3.ValenceSymTau: (
        [Atom.C, Atom.F, Atom.H, Atom.H, Atom.H],
        [1.38, 1.09, 1.09, 1.09, 1.9, 1.9, 1.9, 0.0, 0.0],
    ),
    C.generic.Cartesian: ([Atom.H, Atom.H], [0.0, 0.0, 0.0, 0.0, 0.0, 0.74]),
}


def _name(cls):
    return f"{cls.__module__.rsplit('.', 1)[1]}.{cls.__name__}"


def _concrete_systems():
    """Every concrete coordinate system defined in a topology module."""
    out = []
    for mod_name in TOPOLOGIES:
        mod = getattr(C, mod_name)
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, CoordinateSystem) and not inspect.isabstract(cls):
                if cls.__module__ == mod.__name__ or mod_name == "generic":
                    out.append(cls)
    return out


def test_package_exports_only_topology_modules():
    assert sorted(C.__all__) == sorted(TOPOLOGIES)
    assert not [
        n for n, obj in vars(C).items()
        if inspect.isclass(obj) and issubclass(obj, CoordinateSystem)
    ], "pyhami.coords must not export classes directly; use pyhami.coords.<topology>"


@pytest.mark.parametrize("mod_name", [m for m, v in TOPOLOGIES.items() if v])
def test_topology_base(mod_name):
    base_name, natoms = TOPOLOGIES[mod_name]
    base = getattr(getattr(C, mod_name), base_name)
    assert inspect.isabstract(base)
    assert base.natoms == natoms


@pytest.mark.parametrize("cls", _concrete_systems(), ids=_name)
def test_name_follows_scheme(cls):
    assert NAME_RE.match(cls.__name__), (
        f"{_name(cls)} does not follow <topology>.<Family>[<Variant>]"
    )


@pytest.mark.parametrize("cls", _concrete_systems(), ids=_name)
def test_class_subclasses_its_topology_base(cls):
    mod_name = cls.__module__.rsplit(".", 1)[1]
    if TOPOLOGIES.get(mod_name) is None:
        assert cls.natoms is None
        return
    base_name, natoms = TOPOLOGIES[mod_name]
    assert issubclass(cls, getattr(getattr(C, mod_name), base_name))
    assert cls.natoms == natoms
    assert cls.atom_order is not None and len(cls.atom_order) == natoms


def test_xy2_is_an_xyz():
    assert issubclass(C.xy2.Valence, C.xyz.Valence)
    assert issubclass(C.xy2.XY2, C.xyz.XYZ)


@pytest.mark.parametrize("cls", list(CASES), ids=_name)
def test_metadata_consistent(cls):
    atoms, q = CASES[cls]
    coords = cls(molecular_masses(atoms))
    q = jnp.asarray(q)
    cart = coords(q)
    assert cart.shape == (len(atoms), 3)
    assert len(coords.units) == len(coords.coordinate_names) == q.shape[0]
    assert coords.frame
    if coords.atom_order is not None:
        assert len(coords.atom_order) == len(atoms)
    assert repr(coords).startswith(_name(cls) + "(")


@pytest.mark.parametrize("cls", [c for c in CASES if c.natoms is not None], ids=_name)
def test_wrong_number_of_masses_raises(cls):
    atoms, _ = CASES[cls]
    with pytest.raises(ValueError, match=f"takes {cls.natoms} masses"):
        cls(molecular_masses(atoms + [Atom.H]))


def test_transformed_and_framed_systems_keep_metadata():
    from pyhami.core.coords import LinearTransformation, TransformedCoordinateSystem
    from pyhami.core.frames import Eckart

    base = C.xy2.Valence(molecular_masses([Atom.S, Atom.H, Atom.H]))
    q_eq = jnp.array([1.336, 1.336, 1.615])
    eck = Eckart(base, q_ref=q_eq)
    assert eck.frame == "eckart"
    assert eck.coordinate_names == base.coordinate_names
    assert eck.atom_order == base.atom_order

    tcs = TransformedCoordinateSystem(base, LinearTransformation(jnp.ones(3), q_eq))
    assert tcs.frame == "bisector"
    assert tcs.atom_order == base.atom_order


@pytest.mark.parametrize(
    "module, old",
    [
        ("pyhami.coords", "MorbidXY3"),
        ("pyhami.coords", "ValenceXY2"),
        ("pyhami.coords", "ValenceXYZ"),
        ("pyhami.coords", "JacobiXYZ"),
        ("pyhami.coords", "ValenceX2Y2"),
        ("pyhami.coords", "ValenceZXY2"),
        ("pyhami.coords", "ValenceXY3Umbrella"),
        ("pyhami.coords", "ValenceZXY3SymTau"),
        ("pyhami.coords", "Cartesian"),
        ("pyhami.coords", "ZMatrix"),
        ("pyhami.core.zmatrix", "ZMatrixCoords"),
        ("pyhami.molecules.h2o.coords", "XYZCoords"),
        ("pyhami.molecules.h2s.coords", "XYZCoords"),
        ("pyhami.molecules.h2s.coords", "ValenceXY2"),
        ("pyhami.molecules.ocs.coords", "XYZCoords"),
        ("pyhami.molecules.hcn.coords", "JacobiCoords"),
        ("pyhami.molecules.hcn.coords", "JacobiXYZ"),
        ("pyhami.molecules.h2o2.coords", "XYZTCoords"),
        ("pyhami.molecules.h2co.coords", "X2YZCoords"),
        ("pyhami.molecules.nh3.coords", "X3YCoords"),
        ("pyhami.molecules.ch3f.coords", "RAlphaSymTau"),
        ("pyhami.molecules.h2s.pes", "Tyuterev"),
        ("pyhami.molecules.h2s.pes", "TyuterevFortran"),
        ("pyhami.molecules.hcn.pes", "Harris"),
        ("pyhami.molecules.hcn.pes", "HarrisFortran"),
        ("pyhami.molecules.nh3.pes", "PolyanskiFortran"),
    ],
)
def test_old_names_removed(module, old):
    assert not hasattr(importlib.import_module(module), old)


@pytest.mark.parametrize(
    "module", ["pyhami.coords.valence", "pyhami.coords.jacobi", "pyhami.coords.cartesian"]
)
def test_old_family_modules_removed(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def _molecule_coord_systems():
    """(molecule, class) for every pyhami.coords class a molecule re-exports."""
    # Walk the directories: some molecules (ch3f, hcooh) have no top-level
    # __init__.py, so pkgutil.iter_modules would skip them.
    from pathlib import Path

    import pyhami.molecules as M

    out = []
    for coords_init in sorted(Path(M.__path__[0]).glob("*/coords/__init__.py")):
        mol = coords_init.parent.parent.name
        mod = importlib.import_module(f"pyhami.molecules.{mol}.coords")
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, CoordinateSystem) and cls.__module__.startswith("pyhami.coords."):
                out.append((mol, cls))
    return out


@pytest.mark.parametrize(
    "mol, cls", _molecule_coord_systems(), ids=lambda x: x if isinstance(x, str) else _name(x)
)
def test_topology_docs_list_molecule(mol, cls):
    """The topology base (or the generic module) names every molecule that uses it."""
    mod_name = cls.__module__.rsplit(".", 1)[1]
    if TOPOLOGIES[mod_name] is None:
        doc = getattr(C, mod_name).__doc__
    else:
        doc = getattr(getattr(C, mod_name), TOPOLOGIES[mod_name][0]).__doc__
    assert f"pyhami.molecules.{mol}`" in doc, (
        f"add {mol} to the molecule list in the docstring of {mod_name}"
    )
